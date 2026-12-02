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

CR7 = {
    "BASE": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
    "RAW_DATA": WORK_DIR + "/clean_v7_data/clean_v7_raw.jsonl",
    "OUT": WORK_DIR + "/clean_v7_data/reader_v7",
    "REPO_SINGLE": "Ketech/qwen3.5-0.8b-clean-reader-v7",
    "PRIVATE": True,
    "HOLDOUT_PER_SRC": 50,
    "NIILC_MAX": 450,
    "MAX_LEN": 8192,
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
assert len(CR7["BASE"][1]) == 40
assert os.path.exists(CR7["RAW_DATA"]), "clean_v7_raw.jsonl が見つからない"
random.seed(CR7["SEED"])
torch.manual_seed(CR7["SEED"])
os.makedirs(CR7["OUT"], exist_ok=True)
CKPT7 = CR7["OUT"] + "/ckpt"
dev = "cuda"

USE_BF16 = torch.cuda.is_bf16_supported()
MODEL_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
tok = AutoTokenizer.from_pretrained(CR7["BASE"][0], revision=CR7["BASE"][1])
END = "<|im_end|>"


def answer_prompt_std(question, contexts):
    context_text = "\n\n".join("[chunk_id=%d] %s\n%s" % (c["chunk_id"], c["title"], c["text"]) for c in contexts)
    return (
        "次の資料だけを根拠に質問に答えてください。資料から答えを確定できない場合は"
        "answer を「資料からは特定できません」、chunk_id を null としてください。\n"
        "回答の説明は含めず、JSONだけを返してください。キーは answer と chunk_id の2つです。"
        "answer は短い回答文字列、chunk_id は回答の根拠として最も直接的な資料の chunk_id(整数)を1つだけにしてください。\n"
        '形式: {"answer":"回答文字列","chunk_id":整数}\n\n'
        "資料:\n" + context_text + "\n\n質問: " + question
    )


def _make_sft_example(rec, rng, do_shuffle):
    ctx = list(rec["contexts"])
    if do_shuffle:
        rng.shuffle(ctx)
    target = json.dumps({"answer": rec["answer"], "chunk_id": int(rec["chunk_id"])},
                        ensure_ascii=False, separators=(",", ":"))
    prompt = answer_prompt_std(rec["question"], ctx)
    p_ids = tok(tok.apply_chat_template([{"role": "user", "content": prompt}],
                                        tokenize=False, add_generation_prompt=True, enable_thinking=False),
                add_special_tokens=False)["input_ids"]
    t_ids = tok(target + END, add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(t_ids) > CR7["MAX_LEN"]:
        return None
    rank = next((i for i, c in enumerate(ctx) if c["chunk_id"] == int(rec["chunk_id"])), -1)
    return {
        "id": rec["id"] + ("-shuf" if do_shuffle else ""),
        "source": rec["source"],
        "type": rec["type"],
        "cite_rule": rec["cite_rule"],
        "cite_rank": rank,
        "p_ids": p_ids,
        "t_ids": t_ids,
    }


def build_splits():
    rng = random.Random(CR7["SEED"])
    raw_rows = [json.loads(l) for l in open(CR7["RAW_DATA"], encoding="utf-8") if l.strip()]
    print("[clean-r7] raw 読み込み: %d 件" % len(raw_rows))

    # 1. 学習データフィルタ
    filtered = []
    for r in raw_rows:
        src, typ, rule = r["source"], r["type"], r["cite_rule"]
        if src == "jemhop" and typ == "comparison" and rule not in ("comparison_gold", "hit_final", "hit_gold"):
            continue
        if src == "jemhop" and typ == "compositional" and rule not in ("hit_final", "hit_gold"):
            continue
        if src == "synth_comp_v2" and rule != "hit_both_hops":
            continue
        if src in ("jaquad", "jsquad") and rule not in ("hit_final", "hit_gold"):
            continue
        if src == "niilc":
            if rule != "hit" or len(str(r["answer"]).strip()) < 2:
                continue
        filtered.append(r)

    # 2. 独立ホールドアウト 150 問を分離
    by_src = {}
    for r in filtered:
        by_src.setdefault(r["source"], []).append(r)
    holdout_ids = set()
    holdout_rows = []
    for src_name in ("synth_comp_v2", "jaquad", "jsquad"):
        pool = list(by_src.get(src_name, []))
        rng.shuffle(pool)
        n_ho = min(CR7["HOLDOUT_PER_SRC"], max(0, len(pool) // 5))
        for r in pool[:n_ho]:
            holdout_ids.add(r["id"])
            holdout_rows.append({
                "id": r["id"],
                "type": r["source"],
                "question": r["question"],
                "answer": str(r["answer"]),
                "gold_titles": r.get("final_titles") or r.get("gold_titles") or [],
                "gold_cid": int(r["chunk_id"]),
                "ctx_ids": [c["chunk_id"] for c in r["contexts"]],
                "ctx_titles": {str(c["chunk_id"]): c["title"] for c in r["contexts"]},
                "prompt": answer_prompt_std(r["question"], r["contexts"]),
            })

    holdout_path = CR7["OUT"] + "/val_holdout150.jsonl"
    with open(holdout_path, "w", encoding="utf-8") as f:
        for r in holdout_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 3. 学習データ構築
    train_examples, niilc_pool = [], []
    train_ids_saved = []
    for r in filtered:
        if r["id"] in holdout_ids:
            continue
        src = r["source"]
        if src == "jemhop":
            ex1 = _make_sft_example(r, rng, do_shuffle=False)
            ex2 = _make_sft_example(r, rng, do_shuffle=True)
            if ex1:
                train_examples.append(ex1)
                train_ids_saved.append(r["id"])
            if ex2:
                train_examples.append(ex2)
        elif src == "niilc":
            ex = _make_sft_example(r, rng, do_shuffle=(rng.random() < 0.5))
            if ex:
                niilc_pool.append((r["id"], ex))
        else:
            ex = _make_sft_example(r, rng, do_shuffle=(rng.random() < 0.5))
            if ex:
                train_examples.append(ex)
                train_ids_saved.append(r["id"])

    rng.shuffle(niilc_pool)
    for rid, ex in niilc_pool[:CR7["NIILC_MAX"]]:
        train_examples.append(ex)
        train_ids_saved.append(rid)

    rng.shuffle(train_examples)
    with open(CR7["OUT"] + "/holdout_ids.json", "w", encoding="utf-8") as f:
        json.dump(sorted(holdout_ids), f, ensure_ascii=False)

    print("[clean-r7] 学習例: %d 件 | 独立ホールドアウト: %d 件 -> %s" % (
        len(train_examples), len(holdout_rows), holdout_path))
    for k, v in sorted(Counter((x["source"], x["type"]) for x in train_examples).items()):
        print("   ", k, v)
    multi_n = sum(1 for x in train_examples if x["source"] in ("jemhop", "synth_comp_v2"))
    print("   複数記事比率: %.1f%% (%d / %d)" % (100.0 * multi_n / max(len(train_examples), 1), multi_n, len(train_examples)))
    print("   正解順位分布:", sorted(Counter(x["cite_rank"] for x in train_examples).items()))
    return train_examples, holdout_path


train_examples, HOLDOUT_PATH = build_splits()

# ---------------------------------------------------------------------
# 学習本体
# ---------------------------------------------------------------------
n_update = math.ceil(len(train_examples) * CR7["EPOCHS"] / CR7["GRAD_ACCUM"])
p70_step = int(n_update * 0.7)
print("[clean-r7] GPU: %s | dtype: %s | 更新 %d（70%%: %d）" % (
    torch.cuda.get_device_name(0), MODEL_DTYPE, n_update, p70_step))

_tcfg = AutoConfig.from_pretrained(CR7["BASE"][0], revision=CR7["BASE"][1])
if hasattr(_tcfg, "get_text_config"):
    _tcfg = _tcfg.get_text_config()
model = AutoModelForCausalLM.from_pretrained(
    CR7["BASE"][0], revision=CR7["BASE"][1], config=_tcfg, torch_dtype=MODEL_DTYPE
).to(dev)
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
lcfg = LoraConfig(r=CR7["LORA_R"], lora_alpha=CR7["LORA_ALPHA"], lora_dropout=CR7["LORA_DROPOUT"],
                  target_modules="all-linear", task_type="CAUSAL_LM")
model = get_peft_model(model, lcfg)
for p in model.parameters():
    if p.requires_grad:
        p.data = p.data.float()
model.print_trainable_parameters()

params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=CR7["LR"], weight_decay=0.01)
sched = get_cosine_schedule_with_warmup(opt, int(n_update * CR7["WARMUP"]), n_update)
scaler = torch.amp.GradScaler("cuda", enabled=not USE_BF16)

step = 0
if os.path.exists(CKPT7 + "/state.pt"):
    st = torch.load(CKPT7 + "/state.pt", map_location="cpu", weights_only=False)
    set_peft_model_state_dict(model, st["lora"])
    opt.load_state_dict(st["opt"])
    sched.load_state_dict(st["sched"])
    if not USE_BF16 and "scaler" in st:
        scaler.load_state_dict(st["scaler"])
    step = st["step"]
    print("[clean-r7] 再開: %d / %d 更新" % (step, n_update))


def _save_ckpt7():
    os.makedirs(CKPT7, exist_ok=True)
    tmp = CKPT7 + "/state.pt.tmp"
    torch.save({"lora": get_peft_model_state_dict(model), "opt": opt.state_dict(),
                "sched": sched.state_dict(), "scaler": scaler.state_dict(), "step": step}, tmp)
    os.replace(tmp, CKPT7 + "/state.pt")


def _loss7(p_ids, t_ids):
    ids = torch.tensor([p_ids + t_ids], device=dev)
    k = len(t_ids) + 1
    with torch.autocast("cuda", dtype=MODEL_DTYPE):
        logits = model(input_ids=ids, logits_to_keep=k).logits
    return torch.nn.functional.cross_entropy(logits[0, :-1].float(), ids[0, -len(t_ids):])


model.train()
order = list(range(len(train_examples)))
random.Random(CR7["SEED"]).shuffle(order)

t0, run_loss, run_n = time.time(), 0.0, 0
while step < n_update:
    batch = order[step * CR7["GRAD_ACCUM"]:(step + 1) * CR7["GRAD_ACCUM"]]
    for i in batch:
        ex = train_examples[i]
        loss = _loss7(ex["p_ids"], ex["t_ids"])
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
    if step % 20 == 0 or step == n_update:
        print("[clean-r7] %d / %d  loss %.4f  lr %.2e  経過 %.0f s" % (
            step, n_update, run_loss / max(run_n, 1), sched.get_last_lr()[0], time.time() - t0))
        run_loss, run_n = 0.0, 0
    if step == p70_step:
        model.save_pretrained(CR7["OUT"] + "/adapter_p70")
        _save_ckpt7()
        print("[clean-r7] 70%% 保存 -> %s/adapter_p70" % CR7["OUT"])
    elif step % CR7["SAVE_EVERY"] == 0 or step == n_update:
        _save_ckpt7()

model.save_pretrained(CR7["OUT"] + "/adapter_final")
print("[clean-r7] 学習完了 -> %s/adapter_final" % CR7["OUT"])
del model
gc.collect()
torch.cuda.empty_cache()


# ---------------------------------------------------------------------
# ローカル検証（holdout150 / dev120）
# ---------------------------------------------------------------------
def _norm_ev7(s):
    return re.sub(r"[\s「」『』、。,.・\-−–—]+", "", unicodedata.normalize("NFKC", str(s))).lower()


def eval_reader_set(model_id, rev, cache_path, adapter_path=None, tag="model"):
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
        gold_titles = {_norm_ev7(t) for t in r.get("gold_titles", [])}
        ctx_titles = r["ctx_titles"]
        em = bool(ans is not None and _norm_ev7(ans) == _norm_ev7(gold_ans))
        if "gold_cid" in r:
            cite_ok = (cid == r["gold_cid"]) or bool(
                cid is not None and str(cid) in ctx_titles and _norm_ev7(ctx_titles[str(cid)]) in gold_titles
            )
        else:
            cite_ok = bool(cid is not None and str(cid) in ctx_titles and _norm_ev7(ctx_titles[str(cid)]) in gold_titles)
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
    keys = ["all"] + sorted({r["type"] for r in eval_rows})
    for k in keys:
        n = st[(k, "n")]
        if n:
            print("%-14s | %3d/%-3d | %3d/%-3d  | %3d/%-3d  | %3d/%-3d" % (
                k, st[(k, "em")], n, st[(k, "json")], n, st[(k, "cite")], n, st[(k, "both")], n))
    del m
    gc.collect()
    torch.cuda.empty_cache()
    return st


eval_reader_set(CR7["BASE"][0], CR7["BASE"][1], HOLDOUT_PATH, CR7["OUT"] + "/adapter_p70", tag="clean_v7_p70")
eval_reader_set(CR7["BASE"][0], CR7["BASE"][1], HOLDOUT_PATH, CR7["OUT"] + "/adapter_final", tag="clean_v7_final")


# ---------------------------------------------------------------------
# マージ・保存・Hugging Face アップロード
# ---------------------------------------------------------------------
def upload_clean_reader_v7(adapter_name="adapter_final", repo=None):
    from huggingface_hub import HfApi, snapshot_download
    from google.colab import userdata

    target_repo = repo or CR7["REPO_SINGLE"]
    full_dir = CR7["OUT"] + "/merged_" + adapter_name

    text = AutoModelForCausalLM.from_pretrained(
        CR7["BASE"][0], revision=CR7["BASE"][1], config=_tcfg, torch_dtype=torch.float16
    )
    text = PeftModel.from_pretrained(text, os.path.join(CR7["OUT"], adapter_name)).merge_and_unload()
    tsd = text.state_dict()

    full = AutoModelForImageTextToText.from_pretrained(CR7["BASE"][0], revision=CR7["BASE"][1], torch_dtype=torch.float16)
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
    snap = snapshot_download(CR7["BASE"][0], revision=CR7["BASE"][1],
                             ignore_patterns=["*.safetensors", "*.safetensors.index.json", "*.bin", "*.pt"])
    shutil.copytree(snap, full_dir,
                    ignore=shutil.ignore_patterns(".cache", ".gitattributes", "*.safetensors*", "*.bin", "*.pt"))
    full.save_pretrained(full_dir, safe_serialization=True)

    readme = (
        "---\nlicense: cc-by-sa-4.0\nbase_model: Qwen/Qwen3.5-0.8B\npipeline_tag: image-text-to-text\n---\n\n"
        "# %s\n\nLeak-free multi-hop & human QA fine-tuned RAG reader model.\n\n"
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
        "(https://creativecommons.org/licenses/by-sa/4.0/). Modified: chained 2-hop QA generated with Qwen/Qwen3.5-0.8B (0-shot) and filtered.\n"
        "- Distributed Wikipedia chunks (`bumbuboon/llm-course-final-2026`, Japanese Wikipedia derived) are licensed under CC BY-SA 4.0 "
        "(https://creativecommons.org/licenses/by-sa/4.0/).\n"
    ) % (target_repo, CR7["BASE"][1])
    with open(os.path.join(full_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme)

    api = HfApi(token=userdata.get("HF_WRITE_TOKEN"))
    api.create_repo(target_repo, private=CR7["PRIVATE"], exist_ok=True)
    info = api.upload_folder(repo_id=target_repo, folder_path=full_dir,
                             delete_patterns=["*.safetensors", "*.safetensors.index.json"],
                             commit_message="Clean Reader v7 (%s)" % adapter_name)
    print("[clean-r7-upload] model    :", target_repo)
    print("[clean-r7-upload] revision :", info.oid)
    return info.oid


