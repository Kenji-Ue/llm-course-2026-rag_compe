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
from peft import LoraConfig, get_peft_model, PeftModel, set_peft_model_state_dict, get_peft_model_state_dict

for _obj_name in ("reranker", "bm25", "V8B_CACHE", "V8B_SELECTIONS", "RERANK_MEMO", "V5_DEBUG", "DENSE_RESULTS"):
    if _obj_name in globals():
        try:
            del globals()[_obj_name]
        except Exception:
            pass
gc.collect()
torch.cuda.empty_cache()

PR8 = {
    "BASE": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
    "V7_BEST": ("Ketech/qwen3.5-0.8b-clean-reader-v7", "ae797e56e5f38920a132898e11346468f4bc5550"),
    "RAW_DATA": WORK_DIR + "/paired_v8_data/paired_v8_raw.jsonl",
    "HOLDOUT_V8_CACHE": WORK_DIR + "/paired_v8_data/val_holdout150_v8_cache.jsonl",
    "DEV120_V8_CACHE": WORK_DIR + "/paired_v8_data/dev120_v8_paired_cache.jsonl",
    "OUT": WORK_DIR + "/paired_v8_data/reader_v8",
    "REPO_SINGLE": "Ketech/qwen3.5-0.8b-paired-reader-v8",
    "REPO_SOUP": "Ketech/qwen3.5-0.8b-paired-reader-v8-soup",
    "PRIVATE": True,
    "SHUFFLE_PROB": 0.30,
    "JEMHOP_REPEAT": 2,
    "JAQUAD_MAX": 600,
    "JSQUAD_MAX": 600,
    "NIILC_MAX": 450,
    "MAX_LEN": 12288,
    "LR": 6e-5,
    "WARMUP": 0.06,
    "GRAD_ACCUM": 4,
    "EPOCHS": 1,
    "LORA_R": 16,
    "LORA_ALPHA": 32,
    "LORA_DROPOUT": 0.05,
    "SAVE_EVERY": 100,
    "SEED": 20261128,
}
assert len(PR8["BASE"][1]) == 40 and len(PR8["V7_BEST"][1]) == 40
if not os.environ.get("HF_TOKEN"):
    try:
        from google.colab import userdata as _ud8
        _tok_hf = _ud8.get("HF_WRITE_TOKEN") or _ud8.get("HF_READ_TOKEN")
        if _tok_hf:
            os.environ["HF_TOKEN"] = _tok_hf
    except Exception:
        pass
assert os.path.exists(PR8["RAW_DATA"]), "paired_v8_raw.jsonl が見つからない"
random.seed(PR8["SEED"])
torch.manual_seed(PR8["SEED"])
os.makedirs(PR8["OUT"], exist_ok=True)
CKPT8 = PR8["OUT"] + "/ckpt"
dev = "cuda"

USE_BF16 = torch.cuda.is_bf16_supported()
MODEL_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
tok = AutoTokenizer.from_pretrained(PR8["BASE"][0], revision=PR8["BASE"][1])
END = "<|im_end|>"


def answer_prompt_std8(question, contexts):
    context_text = "\n\n".join("[chunk_id=%d] %s\n%s" % (c["chunk_id"], c["title"], c["text"]) for c in contexts)
    return (
        "次の資料だけを根拠に質問に答えてください。資料から答えを確定できない場合は"
        "answer を「資料からは特定できません」、chunk_id を null としてください。\n"
        "回答の説明は含めず、JSONだけを返してください。キーは answer と chunk_id の2つです。"
        "answer は短い回答文字列、chunk_id は回答の根拠として最も直接的な資料の chunk_id(整数)を1つだけにしてください。\n"
        '形式: {"answer":"回答文字列","chunk_id":整数}\n\n'
        "資料:\n" + context_text + "\n\n質問: " + question
    )


def _make_ex8(rec, rng, do_shuffle):
    ctx = list(rec["contexts"])
    if do_shuffle:
        rng.shuffle(ctx)
    target = json.dumps({"answer": rec["answer"], "chunk_id": int(rec["chunk_id"])},
                        ensure_ascii=False, separators=(",", ":"))
    prompt = answer_prompt_std8(rec["question"], ctx)
    p_ids = tok(tok.apply_chat_template([{"role": "user", "content": prompt}],
                                        tokenize=False, add_generation_prompt=True, enable_thinking=False),
                add_special_tokens=False)["input_ids"]
    t_ids = tok(target + END, add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(t_ids) > PR8["MAX_LEN"]:
        return None
    rank = next((i for i, c in enumerate(ctx) if c["chunk_id"] == int(rec["chunk_id"])), -1)
    return {
        "id": rec["id"] + ("-shuf" if do_shuffle else ""),
        "source": rec["source"],
        "type": rec["type"],
        "search_mode": rec["search_mode"],
        "cite_rank": rank,
        "p_ids": p_ids,
        "t_ids": t_ids,
    }


def build_train_examples8():
    rng = random.Random(PR8["SEED"])
    raw_rows = [json.loads(l) for l in open(PR8["RAW_DATA"], encoding="utf-8") if l.strip()]
    print("[paired-r8] raw 読み込み: %d 件" % len(raw_rows))

    by_src = {}
    for r in raw_rows:
        src, rule = r["source"], r["cite_rule"]
        if src in ("synth_comp_v3", "synth_comp_v2") and rule != "hit_both_hops":
            continue
        if src == "jemhop_comp" and rule not in ("hit_final", "hit_gold"):
            continue
        if src in ("jaquad", "jsquad") and rule not in ("hit_final", "hit_gold"):
            continue
        if src == "niilc" and (rule != "hit" or len(str(r["answer"]).strip()) < 2):
            continue
        by_src.setdefault(src, []).append(r)

    train_examples = []
    # 1. マルチホップ QA の読み込み
    for src in ("synth_comp_v3", "synth_comp_v2"):
        for r in by_src.get(src, []):
            ex = _make_ex8(r, rng, do_shuffle=(rng.random() < PR8["SHUFFLE_PROB"]))
            if ex:
                train_examples.append(ex)
    for r in by_src.get("jemhop_comp", []):
        for k in range(PR8["JEMHOP_REPEAT"]):
            ex = _make_ex8(r, rng, do_shuffle=(k == 1))
            if ex:
                train_examples.append(ex)

    # 2. 単一記事 QA の読み込み
    for src, lim in (("jaquad", PR8["JAQUAD_MAX"]), ("jsquad", PR8["JSQUAD_MAX"]), ("niilc", PR8["NIILC_MAX"])):
        pool = list(by_src.get(src, []))
        rng.shuffle(pool)
        added = 0
        for r in pool:
            if added >= lim:
                break
            ex = _make_ex8(r, rng, do_shuffle=(rng.random() < PR8["SHUFFLE_PROB"]))
            if ex:
                train_examples.append(ex)
                added += 1

    rng.shuffle(train_examples)
    print("[paired-r8] 最終学習例: %d 件" % len(train_examples))
    for k, v in sorted(Counter((x["source"], x["search_mode"]) for x in train_examples).items()):
        print("   ", k, v)
    multi_n = sum(1 for x in train_examples if x["source"] in ("synth_comp_v3", "synth_comp_v2", "jemhop_comp"))
    print("   2段 QA 比率: %.1f%% (%d / %d) | 比較比率: 0.0%%" % (
        100.0 * multi_n / max(len(train_examples), 1), multi_n, len(train_examples)))
    print("   正解順位分布:", sorted(Counter(x["cite_rank"] for x in train_examples).items()))
    return train_examples


train_examples = build_train_examples8()
assert len(train_examples) >= 500, "学習例が少なすぎる"

# ---------------------------------------------------------------------
# 学習本体
# ---------------------------------------------------------------------
n_update = math.ceil(len(train_examples) * PR8["EPOCHS"] / PR8["GRAD_ACCUM"])
p70_step = int(n_update * 0.7)
print("[paired-r8] GPU: %s | dtype: %s | 更新 %d（70%%: %d）" % (
    torch.cuda.get_device_name(0), MODEL_DTYPE, n_update, p70_step))

_tcfg8 = AutoConfig.from_pretrained(PR8["BASE"][0], revision=PR8["BASE"][1])
if hasattr(_tcfg8, "get_text_config"):
    _tcfg8 = _tcfg8.get_text_config()
model = AutoModelForCausalLM.from_pretrained(
    PR8["BASE"][0], revision=PR8["BASE"][1], config=_tcfg8, torch_dtype=MODEL_DTYPE
).to(dev)
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
lcfg = LoraConfig(r=PR8["LORA_R"], lora_alpha=PR8["LORA_ALPHA"], lora_dropout=PR8["LORA_DROPOUT"],
                  target_modules="all-linear", task_type="CAUSAL_LM")
model = get_peft_model(model, lcfg)
for p in model.parameters():
    if p.requires_grad:
        p.data = p.data.float()
model.print_trainable_parameters()

params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=PR8["LR"], weight_decay=0.01)
sched = get_cosine_schedule_with_warmup(opt, int(n_update * PR8["WARMUP"]), n_update)
scaler = torch.amp.GradScaler("cuda", enabled=not USE_BF16)

step = 0
if os.path.exists(CKPT8 + "/state.pt"):
    st = torch.load(CKPT8 + "/state.pt", map_location="cpu", weights_only=False)
    set_peft_model_state_dict(model, st["lora"])
    opt.load_state_dict(st["opt"])
    sched.load_state_dict(st["sched"])
    if not USE_BF16 and "scaler" in st:
        scaler.load_state_dict(st["scaler"])
    step = st["step"]
    print("[paired-r8] 再開: %d / %d 更新" % (step, n_update))


def _save_ckpt8():
    os.makedirs(CKPT8, exist_ok=True)
    tmp = CKPT8 + "/state.pt.tmp"
    torch.save({"lora": get_peft_model_state_dict(model), "opt": opt.state_dict(),
                "sched": sched.state_dict(), "scaler": scaler.state_dict(), "step": step}, tmp)
    os.replace(tmp, CKPT8 + "/state.pt")


def _loss8(p_ids, t_ids):
    ids = torch.tensor([p_ids + t_ids], device=dev)
    k = len(t_ids) + 1
    with torch.autocast("cuda", dtype=MODEL_DTYPE):
        logits = model(input_ids=ids, logits_to_keep=k).logits
    return torch.nn.functional.cross_entropy(logits[0, :-1].float(), ids[0, -len(t_ids):])


model.train()
order = list(range(len(train_examples)))
random.Random(PR8["SEED"]).shuffle(order)

t0, run_loss, run_n = time.time(), 0.0, 0
while step < n_update:
    batch = order[step * PR8["GRAD_ACCUM"]:(step + 1) * PR8["GRAD_ACCUM"]]
    for i in batch:
        ex = train_examples[i]
        loss = _loss8(ex["p_ids"], ex["t_ids"])
        scaler.scale(loss / len(batch)).backward()
        run_loss += loss.item()
        run_n += 1
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)
    sched.step()
    step += 1
    if step % 25 == 0 or step == n_update:
        print("[paired-r8] %d / %d  loss %.4f  lr %.2e  経過 %.0f s" % (
            step, n_update, run_loss / max(run_n, 1), sched.get_last_lr()[0], time.time() - t0))
        run_loss, run_n = 0.0, 0
    if step == p70_step:
        model.save_pretrained(PR8["OUT"] + "/adapter_p70")
        _save_ckpt8()
        print("[paired-r8] 70%% 保存 -> %s/adapter_p70" % PR8["OUT"])
    elif step % PR8["SAVE_EVERY"] == 0 or step == n_update:
        _save_ckpt8()

model.save_pretrained(PR8["OUT"] + "/adapter_final")
print("[paired-r8] 学習完了 -> %s/adapter_final" % PR8["OUT"])
del model
gc.collect()
torch.cuda.empty_cache()


# ---------------------------------------------------------------------
# ローカル検証: clean_reader_v7 vs paired_v8
# ---------------------------------------------------------------------
def _norm_ev8(s):
    return re.sub(r"[\s「」『』、。,.・\-−–—]+", "", unicodedata.normalize("NFKC", str(s))).lower()


def eval_reader8(model_id, rev, cache_path, adapter_path=None, tag="model"):
    if not os.path.exists(cache_path):
        print("[eval] %s なし -> スキップ" % cache_path)
        return None
    eval_rows = [json.loads(l) for l in open(cache_path, encoding="utf-8") if l.strip()]
    cfg = AutoConfig.from_pretrained(model_id, revision=rev)
    if hasattr(cfg, "get_text_config"):
        cfg = cfg.get_text_config()
    m = AutoModelForCausalLM.from_pretrained(model_id, revision=rev, config=cfg, torch_dtype=MODEL_DTYPE).to(dev)
    if adapter_path:
        m = PeftModel.from_pretrained(m, adapter_path)
    m.eval()

    st = Counter()
    t0 = time.time()
    for r in eval_rows:
        prompt = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = tok(prompt, return_tensors="pt", add_special_tokens=False).to(dev)
        with torch.inference_mode():
            out = m.generate(**inp, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
        raw = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            obj = None
        ans = obj.get("answer") if isinstance(obj, dict) and isinstance(obj.get("answer"), str) else None
        cid = obj.get("chunk_id") if isinstance(obj, dict) else None
        if isinstance(cid, str) and cid.strip().isdigit():
            cid = int(cid.strip())
        if not isinstance(cid, int) or isinstance(cid, bool):
            cid = None

        typ = r["type"]
        gold_ans = str(r["answer"])
        gold_titles = {_norm_ev8(t) for t in r.get("gold_titles", [])}
        ctx_titles = r["ctx_titles"]
        em = bool(ans is not None and _norm_ev8(ans) == _norm_ev8(gold_ans))
        cite_ok = bool(cid is not None and str(cid) in ctx_titles and _norm_ev8(ctx_titles[str(cid)]) in gold_titles)
        both_ok = em and cite_ok

        for k in ("all", typ):
            st[(k, "n")] += 1
            st[(k, "em")] += int(em)
            st[(k, "json")] += int(ans is not None)
            st[(k, "cite")] += int(cite_ok)
            st[(k, "both")] += int(both_ok)

    print("\n=== 評価 [%s] on %s (%.0f s) ===" % (tag, os.path.basename(cache_path), time.time() - t0))
    print("区分             | 回答EM  | JSON適合 | 根拠引用 | 両方一致")
    print("-" * 62)
    for k in ["all"] + sorted({r["type"] for r in eval_rows}):
        n = st[(k, "n")]
        if n:
            print("%-14s | %3d/%-3d | %3d/%-3d  | %3d/%-3d  | %3d/%-3d" % (
                k, st[(k, "em")], n, st[(k, "json")], n, st[(k, "cite")], n, st[(k, "both")], n))
    del m
    gc.collect()
    torch.cuda.empty_cache()
    return st


eval_reader8(PR8["V7_BEST"][0], PR8["V7_BEST"][1], PR8["HOLDOUT_V8_CACHE"], tag="clean_v7")
eval_reader8(PR8["BASE"][0], PR8["BASE"][1], PR8["HOLDOUT_V8_CACHE"], PR8["OUT"] + "/adapter_p70", tag="paired_v8_p70")
eval_reader8(PR8["BASE"][0], PR8["BASE"][1], PR8["HOLDOUT_V8_CACHE"], PR8["OUT"] + "/adapter_final", tag="paired_v8_final")
eval_reader8(PR8["V7_BEST"][0], PR8["V7_BEST"][1], PR8["DEV120_V8_CACHE"], tag="clean_v7")
eval_reader8(PR8["BASE"][0], PR8["BASE"][1], PR8["DEV120_V8_CACHE"], PR8["OUT"] + "/adapter_final", tag="paired_v8_final")


# ---------------------------------------------------------------------
# マージ・保存・Hugging Face アップロード
# ---------------------------------------------------------------------
def upload_paired_reader_v8(adapter_name="adapter_final", soup_alpha=1.0, repo=None):
    from huggingface_hub import HfApi, snapshot_download
    from google.colab import userdata

    target_repo = repo or (PR8["REPO_SINGLE"] if soup_alpha >= 0.999 else PR8["REPO_SOUP"])
    tag = "%s_a%02d" % (adapter_name, int(round(soup_alpha * 100)))
    full_dir = PR8["OUT"] + "/merged_" + tag

    text = AutoModelForCausalLM.from_pretrained(
        PR8["BASE"][0], revision=PR8["BASE"][1], config=_tcfg8, torch_dtype=torch.float16
    )
    text = PeftModel.from_pretrained(text, os.path.join(PR8["OUT"], adapter_name)).merge_and_unload()
    tsd = text.state_dict()

    full = AutoModelForImageTextToText.from_pretrained(PR8["BASE"][0], revision=PR8["BASE"][1], torch_dtype=torch.float16)
    fsd = full.state_dict()

    v7_fsd = None
    if soup_alpha < 0.999:
        v7_full = AutoModelForImageTextToText.from_pretrained(
            PR8["V7_BEST"][0], revision=PR8["V7_BEST"][1], torch_dtype=torch.float16
        )
        v7_fsd = v7_full.state_dict()

    mapped, changed = {}, 0
    for k, v in tsd.items():
        cands = [k.replace("model.", "model.language_model.", 1), k]
        dst = next((c for c in cands if c in fsd and fsd[c].shape == v.shape), None)
        if dst is None:
            raise RuntimeError("対応先なし: " + k)
        if v7_fsd is not None:
            w = (soup_alpha * v.float() + (1.0 - soup_alpha) * v7_fsd[dst].float()).to(torch.float16)
        else:
            w = v
        mapped[dst] = w
        changed += not torch.equal(fsd[dst], w)
    assert changed > 0
    full.load_state_dict({**fsd, **mapped}, strict=True)

    if os.path.exists(full_dir):
        shutil.rmtree(full_dir)
    snap = snapshot_download(PR8["BASE"][0], revision=PR8["BASE"][1],
                             ignore_patterns=["*.safetensors", "*.safetensors.index.json", "*.bin", "*.pt"])
    shutil.copytree(snap, full_dir,
                    ignore=shutil.ignore_patterns(".cache", ".gitattributes", "*.safetensors*", "*.bin", "*.pt"))
    full.save_pretrained(full_dir, safe_serialization=True)

    readme = (
        "---\nlicense: cc-by-sa-4.0\nbase_model: Qwen/Qwen3.5-0.8B\npipeline_tag: image-text-to-text\n---\n\n"
        "# %s\n\nPaired multi-hop RAG reader trained on classifier-free v8_bridge_v2 retrieval outputs.\n\n"
        "## Base Model\n- `Qwen/Qwen3.5-0.8B` (Apache-2.0, revision `%s`)\n\n"
        "## Training Datasets & Attribution\n"
        "- JEMHopQA (https://github.com/aiishii/JEMHopQA) is licensed under CC BY-SA 4.0 "
        "(https://creativecommons.org/licenses/by-sa/4.0/). Modified: filtered and reformatted for training.\n"
        "- JaQuAD (https://github.com/SkelterLabsInc/JaQuAD) is licensed under CC BY-SA 3.0 Unported "
        "(https://creativecommons.org/licenses/by-sa/3.0/). Modified: filtered and reformatted for training.\n"
        "- JSQuAD / JGLUE (https://github.com/yahoojapan/JGLUE) is licensed under CC BY-SA 4.0 "
        "(https://creativecommons.org/licenses/by-sa/4.0/). Modified: filtered and reformatted for training.\n"
        "- NIILC QA (https://github.com/mynlp/niilc-qa) is licensed under CC BY-SA 4.0 "
        "(https://creativecommons.org/licenses/by-sa/4.0/). Modified: filtered and reformatted for training.\n"
        "- cl-nagoya/auto-wiki-qa (https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa) is licensed under CC BY-SA 4.0 "
        "(https://creativecommons.org/licenses/by-sa/4.0/). Modified: chained 2-hop QA generated with Qwen/Qwen3.5-0.8B and filtered.\n"
        "- Distributed Wikipedia chunks (`bumbuboon/llm-course-final-2026`, Japanese Wikipedia derived) are licensed under CC BY-SA 4.0 "
        "(https://creativecommons.org/licenses/by-sa/4.0/).\n"
    ) % (target_repo, PR8["BASE"][1])
    with open(os.path.join(full_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme)

    api = HfApi(token=userdata.get("HF_WRITE_TOKEN"))
    api.create_repo(target_repo, private=PR8["PRIVATE"], exist_ok=True)
    info = api.upload_folder(repo_id=target_repo, folder_path=full_dir,
                             delete_patterns=["*.safetensors", "*.safetensors.index.json"],
                             commit_message="Paired Reader v8 (%s, soup_alpha=%.2f)" % (adapter_name, soup_alpha))
    print("[paired-r8-upload] model    :", target_repo)
    print("[paired-r8-upload] revision :", info.oid)
    del text, full, tsd, fsd, mapped
    if v7_fsd is not None:
        del v7_full, v7_fsd
    gc.collect()
    return info.oid


print("\n[paired-r8] 完了！upload_paired_reader_v8('adapter_final', soup_alpha=1.0) または soup_alpha=0.5 でアップロードしてください。")
