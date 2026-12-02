import gc
import json
import os
import random
import re
import subprocess
import time
import unicodedata
from collections import Counter, defaultdict
import torch

BS = {
    "JEMHOP_TRAIN": "/content/JEMHopQA/corpus_ver1.2/train_ver1.2.json",
    "JEMHOP_DEV": "/content/JEMHopQA/corpus_ver1.2/dev_ver1.2.json",
    "SYNTH_V3": WORK_DIR + "/synth_multihop/synth_comp_v3_writer.jsonl",
    "SYNTH_V2": WORK_DIR + "/synth_multihop/synth_comp_v2_clean.jsonl",
    "OUT": WORK_DIR + "/bridge_selector_v1",
    "SYNTH_N": 1200,
    "TOP_PASSAGES": 6,
    "SNIPPET_CHARS": 850,
    "MAX_CAND_ARTICLES": 25,
    "SEED": 20261128,
}
if TARGET_QUESTIONS:
    raise RuntimeError("本番の質問が入っている。QUESTION_LIMIT = 0 にしてから実行すること")
if not os.path.exists(BS["JEMHOP_TRAIN"]):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/aiishii/JEMHopQA", "/content/JEMHopQA"], check=True)
os.makedirs(BS["OUT"], exist_ok=True)
random.seed(BS["SEED"])
torch.manual_seed(BS["SEED"])

_PAREN_BS = re.compile(r"\s*[\(（][^\)）]*[\)）]$")


def _nbs(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(s))).lower()


def _clean_rel_bs(rel):
    return re.sub(r"[_/・]+", " ", unicodedata.normalize("NFKC", str(rel)).strip())


def select_prompt_passages(passages):
    picked, overflow, per_t = [], [], {}
    lim = BS["TOP_PASSAGES"]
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


def extract_bridge_candidates(question, passages, max_cands=25):
    shown = select_prompt_passages(passages)
    top1_title = shown[0]["title"] if shown else ""
    weight = defaultdict(float)
    max_df = V5["B_MAX_TITLE_DF"]
    if top1_title:
        df1, idf1 = title_specificity(top1_title)
        if df1 < max_df:
            weight[top1_title] += idf1 * 0.5
    # 1. 提示スニペット本文に出てくる実在記事名（高 DF 汎用記事は除外）
    for rank, c in enumerate(shown):
        snip = c["text"][:BS["SNIPPET_CHARS"]]
        for _, titles in match_titles(snip, SURFACE):
            ordered = sorted(titles, key=lambda t: (len(t), t))
            for t in ordered[:2]:
                if t == c["title"]:
                    continue
                df, idf = title_specificity(t)
                if df >= max_df:
                    continue
                mul = 0.5 if t == top1_title else 1.0
                weight[t] += (idf / (rank + 1.0)) * mul
    # 2. 質問文に出てくる実在記事名（比較・複数対象も保護）
    for _, titles in match_titles(question, SURFACE):
        ordered = sorted(titles, key=lambda t: (len(t), t))
        for t in ordered[:2]:
            df, idf = title_specificity(t)
            if df >= max_df:
                continue
            mul = 0.5 if t == top1_title else 1.5
            weight[t] += idf * mul
    return sorted(weight, key=lambda t: (-weight[t], len(t), t))[:max_cands]


def _stage_a_bs(query):
    saved_b, saved_q = V5["B_MAX_ARTICLES"], V5["Q_MAX_ARTICLES"]
    V5["B_MAX_ARTICLES"] = 0
    V5["Q_MAX_ARTICLES"] = max(saved_q, 3)
    try:
        ctx = retrieve_v5(query)
    finally:
        V5["B_MAX_ARTICLES"] = saved_b
        V5["Q_MAX_ARTICLES"] = saved_q
    return ctx


def _load_jemhop_comp(path, prefix):
    out = []
    for i, r in enumerate(json.load(open(path, encoding="utf-8"))):
        if r.get("type") != "compositional":
            continue
        ans = str(r["answer"])
        der = [d for d in r.get("derivations", []) if isinstance(d, list) and len(d) >= 3]
        if not der:
            continue
        step2 = None
        for d in der:
            objs = d[2] if isinstance(d[2], list) else [d[2]]
            if any(_nbs(o) == _nbs(ans) for o in objs):
                step2 = d
                break
        if step2 is None:
            step2 = der[-1]
        ent = str(step2[0]).strip()
        rel = _clean_rel_bs(step2[1])
        out.append({
            "id": "%s-%s" % (prefix, r.get("qid", i)),
            "source": "jemhop",
            "question": r["question"],
            "bridge": ent,
            "subquery": ("%s %s" % (ent, rel)).strip(),
        })
    return out


def _build_stage_a_cache(items, cache_path):
    done = {}
    if os.path.exists(cache_path):
        for l in open(cache_path, encoding="utf-8"):
            if l.strip():
                try:
                    r = json.loads(l)
                    done[r["id"]] = r
                except json.JSONDecodeError:
                    pass
    todo = [it for it in items if it["id"] not in done]
    print("[bridge-cache] %s: 作成済み %d / 残り %d" % (os.path.basename(cache_path), len(done), len(todo)))
    t0 = time.time()
    for s in range(0, len(todo), 256):
        batch = todo[s:s + 256]
        # リランカー一時退避して dense 検索
        for attr in ("model", "_model"):
            m = getattr(reranker, attr, None)
            if m is not None and hasattr(m, "to"):
                m.to("cpu")
                break
        gc.collect()
        torch.cuda.empty_cache()
        ensure_dense([it["question"] for it in batch])
        for attr in ("model", "_model"):
            m = getattr(reranker, attr, None)
            if m is not None and hasattr(m, "to"):
                m.to("cuda")
                break
        with open(cache_path, "a", encoding="utf-8") as fo:
            for it in batch:
                ctx = _stage_a_bs(it["question"])
                cands = extract_bridge_candidates(it["question"], ctx, BS["MAX_CAND_ARTICLES"])
                rec = dict(it, passages=ctx, candidates=cands)
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done[it["id"]] = rec
        RERANK_MEMO.clear()
        V5_DEBUG.clear()
        for d in DENSE_RESULTS.values():
            d.clear()
        print("[bridge-cache] Stage A 進捗 %d / %d（%.0f s）" % (min(s + 256, len(todo)), len(todo), time.time() - t0))
    return [done[it["id"]] for it in items if it["id"] in done]


# 1. データ準備（JEMHopQA compositional + synth_comp_v3_writer + dev compositional）
tr_items = _load_jemhop_comp(BS["JEMHOP_TRAIN"], "jh-tr")
synth_path = BS["SYNTH_V3"] if os.path.exists(BS["SYNTH_V3"]) else BS["SYNTH_V2"]
assert os.path.exists(synth_path), "synth_comp_v3_writer.jsonl (または v2) が見つからない"
synth_rows = [json.loads(l) for l in open(synth_path, encoding="utf-8") if l.strip()]
random.Random(BS["SEED"]).shuffle(synth_rows)
_b_cnt, _ba_seen, _skipped_hub, _added_synth = Counter(), set(), 0, 0
for r in synth_rows:
    b = r["bridge_entity"]
    df_b, _ = title_specificity(b)
    if df_b >= V5["B_MAX_TITLE_DF"]:
        _skipped_hub += 1
        continue
    ba_key = (_nbs(b), _nbs(r.get("answer", "")))
    if ba_key in _ba_seen or _b_cnt[b] >= 3:
        continue
    _ba_seen.add(ba_key)
    _b_cnt[b] += 1
    tr_items.append({
        "id": r["id"],
        "source": "synth",
        "question": r["question"],
        "bridge": b,
        "subquery": r["subquery"],
    })
    _added_synth += 1
    if _added_synth >= BS["SYNTH_N"]:
        break
print("[bridge-cache] synth 採用 %d 件（超汎用中継除外 %d 件 / ユニーク中継記事 %d）" % (
    _added_synth, _skipped_hub, len(_b_cnt)))
dev_items = _load_jemhop_comp(BS["JEMHOP_DEV"], "jh-dev")

# 2. Stage A キャッシュ構築・保存
tr_cached = _build_stage_a_cache(tr_items, BS["OUT"] + "/bridge_train_stage_a_v2.jsonl")
dev_cached = _build_stage_a_cache(dev_items, BS["OUT"] + "/bridge_dev47_stage_a_v2.jsonl")
print("[bridge-cache] 完了: train=%d 件, dev=%d 件 -> %s" % (len(tr_cached), len(dev_cached), BS["OUT"]))
