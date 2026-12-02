import gc
import json
import math
import os
import pickle
import random
import re
import subprocess
import time
import unicodedata
from collections import defaultdict
import torch
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

QW = {
    "BASE": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
    "JEMHOP_TRAIN": "/content/JEMHopQA/corpus_ver1.2/train_ver1.2.json",
    "TITLE_INDEX": WORK_DIR + "/title_index_v1.pkl",
    "OUT_DIR": WORK_DIR + "/synth_multihop",
    "WRITER_ADAPTER": WORK_DIR + "/synth_multihop/question_writer_lora",
    "OUT_JSONL": WORK_DIR + "/synth_multihop/synth_comp_v3_writer.jsonl",
    "MAX_SCAN": 2400000,
    "MAX_PAIRS": 9000,
    "MAX_PER_BRIDGE": 4,
    "MAX_ANS_LEN": 20,
    "GEN_BATCH": 64,
    "LR": 1e-4,
    "EPOCHS": 3,
    "GRAD_ACCUM": 4,
    "SEED": 20261128,
}
assert len(QW["BASE"][1]) == 40
assert os.path.exists(QW["TITLE_INDEX"]), "title_index_v1.pkl が見つからない"
os.makedirs(QW["OUT_DIR"], exist_ok=True)
random.seed(QW["SEED"])
torch.manual_seed(QW["SEED"])
dev = "cuda"

if not os.path.exists(QW["JEMHOP_TRAIN"]):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/aiishii/JEMHopQA", "/content/JEMHopQA"], check=True)

YESNO_QW = {"はい", "いいえ", "yes", "no", "YES", "NO", "Yes", "No"}
_PAREN_QW = re.compile(r"\s*[\(（][^\)）]*[\)）]$")
_STOP_B_QW = re.compile(r"^[0-9０-９]+(年|月|日|世紀|年代)?$")


def _nqw(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(s))).lower()


def _base_qw(t):
    return _PAREN_QW.sub("", unicodedata.normalize("NFKC", str(t))).strip()


def _clean_rel_qw(rel):
    return re.sub(r"[_/・]+", " ", unicodedata.normalize("NFKC", str(rel)).strip())


def writer_prompt(title_a, q1, q2_masked):
    return (
        "次の2つの質問を、自然な1文の日本語の質問に統合してください。\n"
        "条件: [X]（質問1の答え）は使わず、「%s」を含め、質問文だけを1行で出力すること。\n"
        "質問1: %s\n"
        "質問2: %s"
    ) % (_base_qw(title_a), q1, q2_masked)


# ---------------------------------------------------------------------
# 1. JEMHopQA compositional から Question Writer を LoRA 学習
# ---------------------------------------------------------------------
USE_BF16 = torch.cuda.is_bf16_supported()
DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
tok = AutoTokenizer.from_pretrained(QW["BASE"][0], revision=QW["BASE"][1], padding_side="left")
if tok.pad_token_id is None:
    tok.pad_token_id = tok.eos_token_id
END = "<|im_end|>"

_cfg = AutoConfig.from_pretrained(QW["BASE"][0], revision=QW["BASE"][1])
if hasattr(_cfg, "get_text_config"):
    _cfg = _cfg.get_text_config()


def build_writer_train():
    rows = json.load(open(QW["JEMHOP_TRAIN"], encoding="utf-8"))
    exs = []
    for r in rows:
        if r.get("type") != "compositional":
            continue
        ans = str(r["answer"])
        der = [d for d in r.get("derivations", []) if isinstance(d, list) and len(d) >= 3]
        if len(der) < 2:
            continue
        step2 = None
        for d in der:
            objs = d[2] if isinstance(d[2], list) else [d[2]]
            if any(_nqw(o) == _nqw(ans) for o in objs):
                step2 = d
                break
        if step2 is None:
            step2 = der[-1]
        step1 = next((d for d in der if d is not step2), None)
        if step1 is None:
            continue
        s1, p1 = str(step1[0]).strip(), _clean_rel_qw(step1[1])
        p2 = _clean_rel_qw(step2[1])
        q1 = "%sの%sは何ですか？" % (_base_qw(s1), p1)
        q2_m = "[X]の%sは何ですか？" % p2
        prompt = writer_prompt(s1, q1, q2_m)
        gold_q = str(r["question"]).strip()
        p_txt = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                        tokenize=False, add_generation_prompt=True, enable_thinking=False)
        p_ids = tok(p_txt, add_special_tokens=False)["input_ids"]
        t_ids = tok(gold_q + END, add_special_tokens=False)["input_ids"]
        exs.append((p_ids, t_ids))
    print("[q-writer] JEMHopQA compositional 学習例: %d 件" % len(exs))
    return exs


model = AutoModelForCausalLM.from_pretrained(
    QW["BASE"][0], revision=QW["BASE"][1], config=_cfg, torch_dtype=DTYPE
).to(dev)
model.config.use_cache = False

if os.path.exists(QW["WRITER_ADAPTER"] + "/adapter_config.json"):
    from peft import PeftModel
    print("[q-writer] 既存の Question Writer アダプタを再利用:", QW["WRITER_ADAPTER"])
    model = PeftModel.from_pretrained(model, QW["WRITER_ADAPTER"]).merge_and_unload().to(dev).eval()
else:
    train_exs = build_writer_train()
    lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    params = [p for p in model.parameters() if p.requires_grad]
    n_upd = math.ceil(len(train_exs) * QW["EPOCHS"] / QW["GRAD_ACCUM"])
    opt = torch.optim.AdamW(params, lr=QW["LR"], weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, int(n_upd * 0.08), n_upd)
    scaler = torch.amp.GradScaler("cuda", enabled=not USE_BF16)

    order = []
    for ep in range(QW["EPOCHS"]):
        idx = list(range(len(train_exs)))
        random.Random(QW["SEED"] + ep).shuffle(idx)
        order.extend(idx)

    model.train()
    t0, step, rloss, rn = time.time(), 0, 0.0, 0
    while step < n_upd:
        batch = order[step * QW["GRAD_ACCUM"]:(step + 1) * QW["GRAD_ACCUM"]]
        for i in batch:
            p_ids, t_ids = train_exs[i]
            ids = torch.tensor([p_ids + t_ids], device=dev)
            with torch.autocast("cuda", dtype=DTYPE):
                logits = model(input_ids=ids, logits_to_keep=len(t_ids) + 1).logits
            loss = torch.nn.functional.cross_entropy(logits[0, :-1].float(), ids[0, -len(t_ids):])
            scaler.scale(loss / len(batch)).backward()
            rloss += loss.item()
            rn += 1
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        step += 1
        if step % 30 == 0 or step == n_upd:
            print("[q-writer] %d / %d  loss %.4f  経過 %.0f s" % (step, n_upd, rloss / max(rn, 1), time.time() - t0))
            rloss, rn = 0.0, 0

    model.save_pretrained(QW["WRITER_ADAPTER"])
    model = model.merge_and_unload().to(dev).eval()
    print("[q-writer] 学習＆マージ完了（%.0f s）" % (time.time() - t0))


# ---------------------------------------------------------------------
# 2. auto-wiki-qa から 2ホップ連鎖ペアを収集
# ---------------------------------------------------------------------
with open(QW["TITLE_INDEX"], "rb") as f:
    _chunks_of_qw = pickle.load(f)["chunks_of"]
CORPUS_TITLES_QW = set(_chunks_of_qw.keys())
BASE_TO_TITLE_QW = {}
for t in sorted(CORPUS_TITLES_QW, key=lambda x: (len(x), x)):
    bt = _base_qw(t)
    if len(bt) >= 2 and not _STOP_B_QW.match(bt) and bt not in BASE_TO_TITLE_QW:
        BASE_TO_TITLE_QW[bt] = t

from datasets import load_dataset
t_scan = time.time()
ds = load_dataset("cl-nagoya/auto-wiki-qa", split="train", streaming=True)
hop1_by_b, hop2_by_t = defaultdict(list), defaultdict(list)

for idx, r in enumerate(ds):
    if idx >= QW["MAX_SCAN"]:
        break
    title = str(r.get("title") or "").strip()
    if title not in CORPUS_TITLES_QW:
        continue
    q = str(r.get("query") or "").strip()
    ans = str(r.get("answer") or "").strip()
    txt = str(r.get("text") or "")
    if not q or not ans or ans in YESNO_QW or len(ans) > QW["MAX_ANS_LEN"]:
        continue
    if _nqw(ans) not in _nqw(txt):
        continue
    bt = _base_qw(title)
    q_nfkc = unicodedata.normalize("NFKC", q)
    if len(bt) >= 2 and bt in q_nfkc and len(hop2_by_t[title]) < 5:
        hop2_by_t[title].append((q, ans))
    ans_norm = unicodedata.normalize("NFKC", ans).strip()
    bridge = BASE_TO_TITLE_QW.get(ans_norm)
    if bridge and bridge != title and len(ans_norm) >= 2 and len(bt) >= 2 and bt in q_nfkc and len(hop1_by_b[bridge]) < 6:
        hop1_by_b[bridge].append((title, q, ans_norm))
    if (idx + 1) % 400000 == 0:
        print("[q-writer] scan %d 行（%.0f s）| 共通中継記事 %d" % (
            idx + 1, time.time() - t_scan, len(set(hop1_by_b) & set(hop2_by_t))))

rng = random.Random(QW["SEED"])
raw_pairs = []
bridges = sorted(set(hop1_by_b) & set(hop2_by_t))
rng.shuffle(bridges)
for b in bridges:
    h1s, h2s = list(hop1_by_b[b]), list(hop2_by_t[b])
    rng.shuffle(h1s)
    rng.shuffle(h2s)
    added = 0
    for ta, q1, b_surf in h1s:
        for q2, a2 in h2s:
            if _nqw(a2) in (_nqw(ta), _nqw(b), _nqw(b_surf)):
                continue
            raw_pairs.append({"title_a": ta, "title_b": b, "bridge_surface": b_surf,
                              "q1": q1, "q2": q2, "answer": a2})
            added += 1
            if added >= QW["MAX_PER_BRIDGE"]:
                break
        if added >= QW["MAX_PER_BRIDGE"]:
            break
    if len(raw_pairs) >= QW["MAX_PAIRS"]:
        break
print("[q-writer] 2ホップペア抽出完了: %d 件（%.0f s）" % (len(raw_pairs), time.time() - t_scan))


def _mask_q2_qw(p):
    q2_m = unicodedata.normalize("NFKC", p["q2"])
    for target in sorted({p["bridge_surface"], _base_qw(p["title_b"]), p["title_b"]}, key=len, reverse=True):
        tn = unicodedata.normalize("NFKC", target).strip()
        if tn and tn in q2_m:
            q2_m = q2_m.replace(tn, "[X]")
    return q2_m


# ---------------------------------------------------------------------
# 3. Question Writer で 2ホップ質問を一括生成・フィルタ保存
# ---------------------------------------------------------------------
rewritten = []
bs = QW["GEN_BATCH"]
t_gen = time.time()
for s in range(0, len(raw_pairs), bs):
    bp = raw_pairs[s:s + bs]
    texts = [
        tok.apply_chat_template([{"role": "user", "content": writer_prompt(p["title_a"], p["q1"], _mask_q2_qw(p))}],
                                tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for p in bp
    ]
    inp = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    with torch.inference_mode():
        out = model.generate(
            **inp, max_new_tokens=80, do_sample=True, temperature=0.7, top_p=0.9,
            pad_token_id=tok.eos_token_id
        )
    in_len = inp["input_ids"].shape[1]
    for row_out in out:
        txt = tok.decode(row_out[in_len:], skip_special_tokens=True).strip()
        line = txt.splitlines()[0].strip() if txt else ""
        line = re.sub(r"^(統合した質問|質問)\s*[:：]\s*", "", line).strip()
        rewritten.append(line)
    if (s + bs) % (bs * 15) == 0 or (s + bs) >= len(raw_pairs):
        print("[q-writer] 生成 %d / %d（%.0f s）" % (min(s + bs, len(raw_pairs)), len(raw_pairs), time.time() - t_gen))

del model
gc.collect()
torch.cuda.empty_cache()

kept, drops, seen_q_norm = [], defaultdict(int), set()
for i, (p, q_new) in enumerate(zip(raw_pairs, rewritten)):
    q_n = _nqw(q_new)
    if q_n in seen_q_norm:
        drops["dup_q"] += 1
        continue
    if len(q_new) < 12 or len(q_new) > 100:
        drops["len"] += 1
        continue
    if "[x]" in q_n or "質問1" in q_new or "質問2" in q_new:
        drops["meta"] += 1
        continue
    if _nqw(p["bridge_surface"]) in q_n or _nqw(_base_qw(p["title_b"])) in q_n:
        drops["bridge_leak"] += 1
        continue
    if _nqw(p["answer"]) in q_n:
        drops["answer_leak"] += 1
        continue
    if _nqw(_base_qw(p["title_a"])) not in q_n:
        drops["missing_a"] += 1
        continue
    if not any(q_new.endswith(suf) for suf in ("？", "?", "か。", "か", "ですか", "ですか。", "でしょう", "でしょうか", "は何ですか", "は誰ですか")):
        drops["not_q"] += 1
        continue
    seen_q_norm.add(q_n)
    kept.append({
        "id": "synth-qw-%05d" % i,
        "source": "synth_comp_v3",
        "type": "compositional",
        "question": q_new,
        "answer": p["answer"],
        "gold_titles": [p["title_a"], p["title_b"]],
        "final_titles": [p["title_b"]],
        "bridge_entity": p["title_b"],
        "bridge_surface": p["bridge_surface"],
        "subquery": p["q2"],
        "q1": p["q1"],
    })

with open(QW["OUT_JSONL"], "w", encoding="utf-8") as fo:
    for r in kept:
        fo.write(json.dumps(r, ensure_ascii=False) + "\n")

print("[q-writer] ★完了: 採用 %d / %d 件 (通過率 %.1f%%) -> %s" % (
    len(kept), len(raw_pairs), 100.0 * len(kept) / max(len(raw_pairs), 1), QW["OUT_JSONL"]))
print("[q-writer] 除外内訳:", dict(drops))
for ex in kept[:8]:
    print("  例:", ex["question"], "| 中継:", ex["bridge_entity"], "| 答:", ex["answer"])
