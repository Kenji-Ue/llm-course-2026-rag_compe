import gc
import json
import os
import pickle
import random
import re
import time
import unicodedata
from collections import defaultdict

SYNTH2 = {
    "TITLE_INDEX": WORK_DIR + "/title_index_v1.pkl",
    "OUT": WORK_DIR + "/synth_multihop/synth_comp_v2_clean.jsonl",
    "MODEL": "Qwen/Qwen3.5-0.8B",
    "REVISION": "2fc06364715b967f1860aea9cf38778875588b17",
    "MAX_SCAN": 2400000,
    "MAX_PAIRS": 8000,
    "MAX_PER_BRIDGE": 4,
    "MAX_ANS_LEN": 20,
    "BATCH_SIZE": 48,
    "SEED": 20261127,
}
YESNO2 = {"はい", "いいえ", "yes", "no", "YES", "NO", "Yes", "No"}
_PAREN2 = re.compile(r"\s*[\(（][^\)）]*[\)）]$")
_STOP_BRIDGE2 = re.compile(r"^[0-9０-９]+(年|月|日|世紀|年代)?$")


def _ns2(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(s))).lower()


def _base_title2(t):
    return _PAREN2.sub("", unicodedata.normalize("NFKC", str(t))).strip()


# ---------------------------------------------------------------------
# 1. 配布コーパスの記事タイトル集合を読み込み
# ---------------------------------------------------------------------
assert os.path.exists(SYNTH2["TITLE_INDEX"]), "title_index_v1.pkl が必要"
with open(SYNTH2["TITLE_INDEX"], "rb") as f:
    _chunks_of2 = pickle.load(f)["chunks_of"]

CORPUS_TITLES2 = set(_chunks_of2.keys())
BASE_TO_TITLE2 = {}
for t in sorted(CORPUS_TITLES2, key=lambda x: (len(x), x)):
    bt = _base_title2(t)
    if len(bt) >= 2 and not _STOP_BRIDGE2.match(bt) and bt not in BASE_TO_TITLE2:
        BASE_TO_TITLE2[bt] = t
print("[synth-v2] 配布コーパス記事数: %d / 照合ベース数: %d" % (len(CORPUS_TITLES2), len(BASE_TO_TITLE2)))

# ---------------------------------------------------------------------
# 2. cl-nagoya/auto-wiki-qa 全件走査で 2ホップ連鎖ペアを収集
# ---------------------------------------------------------------------
from datasets import load_dataset

t0 = time.time()
ds = load_dataset("cl-nagoya/auto-wiki-qa", split="train", streaming=True)
hop1_by_bridge = defaultdict(list)
hop2_by_title = defaultdict(list)

for idx, r in enumerate(ds):
    if idx >= SYNTH2["MAX_SCAN"]:
        break
    title = str(r.get("title") or "").strip()
    if title not in CORPUS_TITLES2:
        continue
    q = str(r.get("query") or "").strip()
    ans = str(r.get("answer") or "").strip()
    txt = str(r.get("text") or "")
    if not q or not ans or ans in YESNO2 or len(ans) > SYNTH2["MAX_ANS_LEN"]:
        continue
    if _ns2(ans) not in _ns2(txt):
        continue

    bt = _base_title2(title)
    if len(bt) >= 2 and bt in unicodedata.normalize("NFKC", q) and len(hop2_by_title[title]) < 5:
        hop2_by_title[title].append((q, ans))

    ans_norm = unicodedata.normalize("NFKC", ans).strip()
    bridge = BASE_TO_TITLE2.get(ans_norm)
    if bridge and bridge != title and len(ans_norm) >= 2:
        if len(bt) >= 2 and bt in unicodedata.normalize("NFKC", q) and len(hop1_by_bridge[bridge]) < 6:
            hop1_by_bridge[bridge].append((title, q, ans_norm))

    if (idx + 1) % 250000 == 0:
        common = set(hop1_by_bridge.keys()) & set(hop2_by_title.keys())
        print("[synth-v2] scan %d 行（%.0f s）| 共通中継記事: %d" % (idx + 1, time.time() - t0, len(common)))

rng = random.Random(SYNTH2["SEED"])
raw_pairs = []
common_bridges = sorted(set(hop1_by_bridge.keys()) & set(hop2_by_title.keys()))
rng.shuffle(common_bridges)
for b in common_bridges:
    h1s = list(hop1_by_bridge[b])
    h2s = list(hop2_by_title[b])
    rng.shuffle(h1s)
    rng.shuffle(h2s)
    added = 0
    for title_a, q1, b_surf in h1s:
        for q2, a2 in h2s:
            if _ns2(a2) in (_ns2(title_a), _ns2(b), _ns2(b_surf)):
                continue
            raw_pairs.append({
                "title_a": title_a, "title_b": b, "bridge_surface": b_surf,
                "q1": q1, "q2": q2, "answer": a2,
            })
            added += 1
            if added >= SYNTH2["MAX_PER_BRIDGE"]:
                break
        if added >= SYNTH2["MAX_PER_BRIDGE"]:
            break
    if len(raw_pairs) >= SYNTH2["MAX_PAIRS"]:
        break

print("[synth-v2] 2ホップ連鎖ペア抽出完了: %d 件（共通中継記事 %d、%.0f s）" % (
    len(raw_pairs), len(common_bridges), time.time() - t0))
assert len(raw_pairs) > 0

# ---------------------------------------------------------------------
# 3. Qwen/Qwen3.5-0.8B による 0-shot 質問統合
# ---------------------------------------------------------------------
import torch
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM


def _mask_q2_v2(p):
    q2_m = unicodedata.normalize("NFKC", p["q2"])
    for target in sorted({p["bridge_surface"], _base_title2(p["title_b"]), p["title_b"]}, key=len, reverse=True):
        tn = unicodedata.normalize("NFKC", target).strip()
        if tn and tn in q2_m:
            q2_m = q2_m.replace(tn, "[X]")
    return q2_m


def _rewrite_prompt_clean(p):
    return (
        "次の2つの質問を1つの自然な日本語の質問文に統合してください。\n"
        "前提: 質問1の答えが [X] です。\n"
        "手順: 質問2に含まれる [X] の部分を、質問1が指す対象を表す名詞句に置き換えて1文の質問にしてください。\n"
        "条件:\n"
        "- 統合した質問文だけを1行で出力すること（前置き・説明・括弧注釈は書かない）\n"
        "- [X] という記号は残さないこと\n"
        "- 「%s」という語は必ず質問文に残すこと\n\n"
        "質問1: %s\n"
        "質問2: %s\n"
        "統合した質問:"
    ) % (_base_title2(p["title_a"]), p["q1"], _mask_q2_v2(p))


os.makedirs(os.path.dirname(SYNTH2["OUT"]), exist_ok=True)
tok = AutoTokenizer.from_pretrained(SYNTH2["MODEL"], revision=SYNTH2["REVISION"], padding_side="left")
if tok.pad_token_id is None:
    tok.pad_token_id = tok.eos_token_id
_cfg = AutoConfig.from_pretrained(SYNTH2["MODEL"], revision=SYNTH2["REVISION"])
if hasattr(_cfg, "get_text_config"):
    _cfg = _cfg.get_text_config()
_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
model = AutoModelForCausalLM.from_pretrained(
    SYNTH2["MODEL"], revision=SYNTH2["REVISION"], config=_cfg, torch_dtype=_dtype
).to("cuda").eval()

rewritten = []
bs = SYNTH2["BATCH_SIZE"]
t1 = time.time()
for s in range(0, len(raw_pairs), bs):
    batch_p = raw_pairs[s:s + bs]
    texts = [
        tok.apply_chat_template([{"role": "user", "content": _rewrite_prompt_clean(p)}],
                                tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for p in batch_p
    ]
    inp = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    with torch.inference_mode():
        out = model.generate(**inp, max_new_tokens=80, do_sample=False, pad_token_id=tok.eos_token_id)
    in_len = inp["input_ids"].shape[1]
    for row_out in out:
        txt = tok.decode(row_out[in_len:], skip_special_tokens=True).strip()
        line = txt.splitlines()[0].strip() if txt else ""
        line = re.sub(r"^(統合した質問|質問)\s*[:：]\s*", "", line).strip()
        rewritten.append(line)
    if (s + bs) % (bs * 10) == 0 or (s + bs) >= len(raw_pairs):
        print("[synth-v2] リライト %d / %d（%.0f s）" % (min(s + bs, len(raw_pairs)), len(raw_pairs), time.time() - t1))

del model
gc.collect()
torch.cuda.empty_cache()

# ---------------------------------------------------------------------
# 4. 機械フィルタ・保存
# ---------------------------------------------------------------------
kept = []
drop_reason = defaultdict(int)
for i, (p, q_new) in enumerate(zip(raw_pairs, rewritten)):
    q_n = _ns2(q_new)
    if len(q_new) < 15 or len(q_new) > 100:
        drop_reason["len"] += 1
        continue
    if "[x]" in q_n or "x" == q_n or "質問1" in q_new or "質問2" in q_new:
        drop_reason["unreplaced_or_meta"] += 1
        continue
    if _ns2(p["bridge_surface"]) in q_n or _ns2(_base_title2(p["title_b"])) in q_n:
        drop_reason["bridge_leak"] += 1
        continue
    if _ns2(p["answer"]) in q_n:
        drop_reason["answer_leak"] += 1
        continue
    if _ns2(_base_title2(p["title_a"])) not in q_n:
        drop_reason["missing_title_a"] += 1
        continue
    if not any(q_new.endswith(suf) for suf in ("？", "?", "か。", "か", "ですか", "ですか。", "でしょう", "でしょうか")):
        drop_reason["not_question"] += 1
        continue
    kept.append({
        "id": "synth-clean-%05d" % i,
        "source": "synth_comp",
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

with open(SYNTH2["OUT"], "w", encoding="utf-8") as fo:
    for r in kept:
        fo.write(json.dumps(r, ensure_ascii=False) + "\n")

print("[synth-v2] 完了: 採用 %d / %d 件 -> %s" % (len(kept), len(raw_pairs), SYNTH2["OUT"]))
print("[synth-v2] 除外内訳:", dict(drop_reason))
for ex in kept[:5]:
    print("  例:", ex["question"], "| 中継:", ex["bridge_entity"], "| 答:", ex["answer"])
