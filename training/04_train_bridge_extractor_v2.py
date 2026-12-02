import gc
import json
import math
import os
import random
import re
import shutil
import time
import unicodedata
from collections import Counter
import torch
from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, PeftModel

BV2 = {
    "BASE": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
    "TRAIN_CACHE": WORK_DIR + "/bridge_selector_v1/bridge_train_stage_a_v2.jsonl",
    "DEV_CACHE": WORK_DIR + "/bridge_selector_v1/bridge_dev47_stage_a_v2.jsonl",
    "OUT": WORK_DIR + "/bridge_extractor_v2",
    "REPO": "Ketech/qwen3.5-0.8b-bridge-extractor-v2",
    "PRIVATE": True,
    "TOP_PASSAGES": 6,
    "SNIPPET_CHARS": 850,
    "JEMHOP_REPEAT": 2,
    "MAX_LEN": 8192,
    "LR": 8e-5,
    "WARMUP": 0.06,
    "GRAD_ACCUM": 4,
    "EPOCHS": 1,
    "LORA_R": 16,
    "LORA_ALPHA": 32,
    "LORA_DROPOUT": 0.05,
    "SEED": 20261128,
}
assert os.path.exists(BV2["TRAIN_CACHE"]), "bridge_train_stage_a_v2.jsonl が見つからない"
assert os.path.exists(BV2["DEV_CACHE"]), "bridge_dev47_stage_a_v2.jsonl が見つからない"
os.makedirs(BV2["OUT"], exist_ok=True)
random.seed(BV2["SEED"])
torch.manual_seed(BV2["SEED"])
dev = "cuda"

_PAREN_BV2 = re.compile(r"\s*[\(（][^\)）]*[\)）]$")


def _nbv2(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(s))).lower()


def _base_bv2(t):
    return _PAREN_BV2.sub("", unicodedata.normalize("NFKC", str(t))).strip()


def select_passages_bv2(passages):
    picked, overflow, per_t = [], [], {}
    lim = BV2["TOP_PASSAGES"]
    for c in passages:
        t = c["title"]
        if per_t.get(t, 0) < 2:
            picked.append(c)
            per_t[t] = per_t.get(t, 0) + 1
        else:
            overflow.append(c)
        if len(picked) >= lim:
            break
    if len(picked) < lim:
        picked.extend(overflow[:lim - len(picked)])
    return picked[:lim]


def bridge_v2_prompt(question, passages, shuffle_rng=None):
    shown = list(select_passages_bv2(passages))
    if shuffle_rng is not None:
        shuffle_rng.shuffle(shown)
    p_lines = []
    for i, c in enumerate(shown, 1):
        snip = c["text"][:BV2["SNIPPET_CHARS"]].replace("\n", " ")
        p_lines.append("[%d] %s: %s" % (i, c["title"], snip))
    return (
        "質問と1段目の検索資料を読み、最終的な答えを得るために次に調べるべき2つ目の対象（Wikipedia記事名や固有名詞）と、"
        "その対象を調べるための短い検索クエリをJSONだけで返してください。\n"
        '形式: {"article":"対象名","subquery":"対象名 知りたい内容"}\n\n'
        "1段目資料:\n" + "\n".join(p_lines) + "\n\n"
        "質問: " + question
    )


def _in_shown_text(bridge, passages):
    shown = select_passages_bv2(passages)
    full = _nbv2(" ".join(c["title"] + " " + c["text"][:BV2["SNIPPET_CHARS"]] for c in shown))
    bn, bb = _nbv2(bridge), _nbv2(_base_bv2(bridge))
    return (len(bn) >= 2 and bn in full) or (len(bb) >= 2 and bb in full)


# リランカーを CPU 退避して VRAM を確保
def _move_rr_bv2(device):
    if "reranker" not in globals() or reranker is None:
        return False
    for attr in ("model", "_model"):
        m = getattr(reranker, attr, None)
        if m is not None and hasattr(m, "to"):
            m.to(device)
            return True
    return False


_moved_rr = _move_rr_bv2("cpu")
gc.collect()
torch.cuda.empty_cache()

tr_cached = [json.loads(l) for l in open(BV2["TRAIN_CACHE"], encoding="utf-8") if l.strip()]
dev_cached = [json.loads(l) for l in open(BV2["DEV_CACHE"], encoding="utf-8") if l.strip()]

USE_BF16 = torch.cuda.is_bf16_supported()
MODEL_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
tok = AutoTokenizer.from_pretrained(BV2["BASE"][0], revision=BV2["BASE"][1])
END = "<|im_end|>"

rng = random.Random(BV2["SEED"])
train_data = []
src_cnt = Counter()
dropped_not_in_txt = dropped_long = 0

for idx, r in enumerate(tr_cached):
    if not _in_shown_text(r["bridge"], r["passages"]):
        dropped_not_in_txt += 1
        continue
    target = json.dumps({"article": r["bridge"], "subquery": r["subquery"]}, ensure_ascii=False)
    t_ids = tok(target + END, add_special_tokens=False)["input_ids"]
    rep = BV2["JEMHOP_REPEAT"] if r["source"] == "jemhop" else 1
    for k in range(rep):
        do_shuf = (k == 1) if rep >= 2 else (idx % 2 == 1)
        p_txt = bridge_v2_prompt(r["question"], r["passages"], shuffle_rng=(rng if do_shuf else None))
        chat = tok.apply_chat_template([{"role": "user", "content": p_txt}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
        p_ids = tok(chat, add_special_tokens=False)["input_ids"]
        if len(p_ids) + len(t_ids) > BV2["MAX_LEN"]:
            dropped_long += 1
            continue
        train_data.append((p_ids, t_ids))
        src_cnt[r["source"]] += 1

print("[bridge-v2] 学習例: %d 件（内訳 %s / 本文未出現除外 %d / 長さ除外 %d）" % (
    len(train_data), dict(src_cnt), dropped_not_in_txt, dropped_long))
assert len(train_data) >= 300, "学習例が少なすぎる"

# 学習
_tcfg = AutoConfig.from_pretrained(BV2["BASE"][0], revision=BV2["BASE"][1])
if hasattr(_tcfg, "get_text_config"):
    _tcfg = _tcfg.get_text_config()

model = AutoModelForCausalLM.from_pretrained(
    BV2["BASE"][0], revision=BV2["BASE"][1], config=_tcfg, torch_dtype=MODEL_DTYPE
).to(dev)
model.config.use_cache = False
model.gradient_checkpointing_enable()
lcfg = LoraConfig(
    r=BV2["LORA_R"], lora_alpha=BV2["LORA_ALPHA"], lora_dropout=BV2["LORA_DROPOUT"],
    target_modules="all-linear", task_type="CAUSAL_LM",
)
model = get_peft_model(model, lcfg)
for p in model.parameters():
    if p.requires_grad:
        p.data = p.data.float()
params = [p for p in model.parameters() if p.requires_grad]

order = []
for _ in range(BV2["EPOCHS"]):
    idx_list = list(range(len(train_data)))
    rng.shuffle(idx_list)
    order.extend(idx_list)
n_upd = math.ceil(len(order) / BV2["GRAD_ACCUM"])
opt = torch.optim.AdamW(params, lr=BV2["LR"], weight_decay=0.01)
sched = get_cosine_schedule_with_warmup(opt, int(n_upd * BV2["WARMUP"]), n_upd)
scaler = torch.amp.GradScaler("cuda", enabled=(not USE_BF16))

print("[bridge-v2] 学習開始: %d 例 / %d 更新 / dtype=%s" % (len(train_data), n_upd, MODEL_DTYPE))
model.train()
t0, step, rloss, rn = time.time(), 0, 0.0, 0
while step < n_upd:
    batch = order[step * BV2["GRAD_ACCUM"]:(step + 1) * BV2["GRAD_ACCUM"]]
    for i in batch:
        p_ids, t_ids = train_data[i]
        ids = torch.tensor([p_ids + t_ids], device=dev)
        with torch.autocast("cuda", dtype=MODEL_DTYPE):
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
        print("[bridge-v2] %d / %d  loss %.4f  lr %.2e  経過 %.0f s" % (
            step, n_upd, rloss / max(rn, 1), sched.get_last_lr()[0], time.time() - t0))
        rloss, rn = 0.0, 0

ad_dir_v2 = BV2["OUT"] + "/adapter_final"
model.save_pretrained(ad_dir_v2)

# ローカル評価
model.eval()
json_ok = art_hit = in_txt_tot = in_txt_hit = 0
for r in dev_cached:
    in_t = _in_shown_text(r["bridge"], r["passages"])
    in_txt_tot += int(in_t)
    p_txt = bridge_v2_prompt(r["question"], r["passages"])
    chat = tok.apply_chat_template([{"role": "user", "content": p_txt}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inp = tok(chat, return_tensors="pt", add_special_tokens=False).to(dev)
    with torch.inference_mode():
        out = model.generate(**inp, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
    raw = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        obj = None
    if isinstance(obj, dict) and isinstance(obj.get("article"), str):
        json_ok += 1
        pred_a = obj["article"].strip()
        g_n, g_b = _nbv2(r["bridge"]), _nbv2(_base_bv2(r["bridge"]))
        hit = (_nbv2(pred_a) == g_n or _nbv2(_base_bv2(pred_a)) == g_b)
        art_hit += int(hit)
        if in_t:
            in_txt_hit += int(hit)

print("\n=== Bridge Extractor v2 (自由抽出・分類器なし) dev47 評価 ===")
print("  JSON適合          : %d / %d" % (json_ok, len(dev_cached)))
print("  中継対象一致      : %d / %d" % (art_hit, len(dev_cached)))
print("  本文出現時の一致  : %d / %d (%.1f%%)" % (in_txt_hit, in_txt_tot, 100.0 * in_txt_hit / max(in_txt_tot, 1)))

del model
gc.collect()
torch.cuda.empty_cache()
if _moved_rr:
    _move_rr_bv2("cuda")


def upload_bridge_v2():
    from huggingface_hub import HfApi, snapshot_download
    from google.colab import userdata

    full_dir = BV2["OUT"] + "/merged_full"
    text = AutoModelForCausalLM.from_pretrained(BV2["BASE"][0], revision=BV2["BASE"][1], config=_tcfg, torch_dtype=torch.float16)
    text = PeftModel.from_pretrained(text, ad_dir_v2).merge_and_unload()
    tsd = text.state_dict()
    full = AutoModelForImageTextToText.from_pretrained(BV2["BASE"][0], revision=BV2["BASE"][1], torch_dtype=torch.float16)
    fsd = full.state_dict()
    mapped, changed = {}, 0
    for k, v in tsd.items():
        cands = [k.replace("model.", "model.language_model.", 1), k]
        dst = next((c for c in cands if c in fsd and fsd[c].shape == v.shape), None)
        if dst is None:
            raise RuntimeError("対応先なし: " + k)
        mapped[dst] = v
        changed += not torch.equal(fsd[dst], v)
    assert changed > 0
    full.load_state_dict({**fsd, **mapped}, strict=True)
    if os.path.exists(full_dir):
        shutil.rmtree(full_dir)
    snap = snapshot_download(BV2["BASE"][0], revision=BV2["BASE"][1],
                             ignore_patterns=["*.safetensors", "*.safetensors.index.json", "*.bin", "*.pt"])
    shutil.copytree(snap, full_dir,
                    ignore=shutil.ignore_patterns(".cache", ".gitattributes", "*.safetensors*", "*.bin", "*.pt"))
    full.save_pretrained(full_dir, safe_serialization=True)

    readme = (
        "---\nlicense: cc-by-sa-4.0\nbase_model: Qwen/Qwen3.5-0.8B\npipeline_tag: image-text-to-text\n---\n\n"
        "# %s\n\nClassifier-free Bridge Entity & Subquery Extractor for 2-hop Wikipedia RAG.\n\n"
        "## Base Model\n- `Qwen/Qwen3.5-0.8B` (Apache-2.0, revision `%s`)\n\n"
        "## Training Datasets & Attribution\n"
        "- JEMHopQA (https://github.com/aiishii/JEMHopQA) is licensed under CC BY-SA 4.0 "
        "(https://creativecommons.org/licenses/by-sa/4.0/). Modified: filtered and reformatted for training.\n"
        "- cl-nagoya/auto-wiki-qa (https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa) is licensed under CC BY-SA 4.0 "
        "(https://creativecommons.org/licenses/by-sa/4.0/). Modified: chained 2-hop QA generated with Qwen/Qwen3.5-0.8B and filtered.\n"
        "- Distributed Wikipedia chunks (`bumbuboon/llm-course-final-2026`, Japanese Wikipedia derived) are licensed under CC BY-SA 4.0 "
        "(https://creativecommons.org/licenses/by-sa/4.0/).\n"
    ) % (BV2["REPO"], BV2["BASE"][1])
    with open(full_dir + "/README.md", "w", encoding="utf-8") as f:
        f.write(readme)

    api = HfApi(token=userdata.get("HF_WRITE_TOKEN"))
    api.create_repo(BV2["REPO"], private=BV2["PRIVATE"], exist_ok=True)
    info = api.upload_folder(folder_path=full_dir, repo_id=BV2["REPO"],
                             commit_message="Upload Bridge Extractor v2 (classifier-free free-form)")
    rev = info.oid
    print("[bridge-v2-upload] model    :", BV2["REPO"])
    print("[bridge-v2-upload] revision :", rev)
    del text, full, tsd, fsd, mapped
    gc.collect()
    return rev


print("\n[bridge-v2] 完了！upload_bridge_v2() を呼んで Hugging Face へアップロードしてください。")
