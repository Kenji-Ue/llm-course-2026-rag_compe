import gc
import glob
import json
import os
import random
import re
import subprocess
import time
import unicodedata
from collections import Counter
import torch

PD8 = {
    "OUT_DIR": WORK_DIR + "/paired_v8_data",
    "RAW_OUT": WORK_DIR + "/paired_v8_data/paired_v8_raw.jsonl",
    "HOLDOUT_V8_CACHE": WORK_DIR + "/paired_v8_data/val_holdout150_v8_cache.jsonl",
    "DEV120_V8_CACHE": WORK_DIR + "/paired_v8_data/dev120_v8_paired_cache.jsonl",
    "V7_HOLDOUT_PATH": WORK_DIR + "/clean_v7_data/reader_v7/val_holdout150.jsonl",
    "BRIDGE_TR_CACHE": WORK_DIR + "/bridge_selector_v1/bridge_train_stage_a_v2.jsonl",
    "SYNTH_V3": WORK_DIR + "/synth_multihop/synth_comp_v3_writer.jsonl",
    "SYNTH_V2": WORK_DIR + "/synth_multihop/synth_comp_v2_clean.jsonl",
    "SYNTH_V3_MAX": 1800,
    "SYNTH_V2_MAX": 900,
    "JAQUAD_N": 1200,
    "JSQUAD_N": 1200,
    "NIILC_N": 700,
    "V8_BATCH": 128,
    "MAX_TOKENS": 16384,
    "SEED": 20261128,
    "TOKENIZER": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
}
YESNO8 = {"はい", "いいえ", "yes", "no", "YES", "NO", "Yes", "No"}
_PAREN8 = re.compile(r"\s*[\(（][^\)）]*[\)）]$")


def _n8(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(s))).lower()


def _base8(t):
    return _PAREN8.sub("", unicodedata.normalize("NFKC", str(t))).strip()


def _ensure_repo8(url, dst):
    if not os.path.exists(dst):
        print("[paired-v8] 取得中:", url, "->", dst)
        subprocess.run(["git", "clone", "--depth", "1", url, dst], check=True)


if TARGET_QUESTIONS:
    raise RuntimeError("本番の質問が入っている。QUESTION_LIMIT = 0 にしてから実行すること")
if "run_v8_bridge_batch" not in globals():
    raise RuntimeError("先に retrieval/train_data_bridge_two_stage_retrieval.py を実行すること")
if "answer_prompt" not in globals():
    raise RuntimeError("[step7.1 generation-config] を先に実行すること（[step7.2] 以降は実行しない）")

_ensure_repo8("https://github.com/aiishii/JEMHopQA", "/content/JEMHopQA")
_ensure_repo8("https://github.com/SkelterLabsInc/JaQuAD", "/content/JaQuAD")
_ensure_repo8("https://github.com/yahoojapan/JGLUE", "/content/JGLUE")
_ensure_repo8("https://github.com/mynlp/niilc-qa", "/content/niilc-qa")

from transformers import AutoTokenizer
_tok8 = AutoTokenizer.from_pretrained(PD8["TOKENIZER"][0], revision=PD8["TOKENIZER"][1])
os.makedirs(PD8["OUT_DIR"], exist_ok=True)
CORPUS_SET8 = set(CHUNKS_OF.keys())

# Bridge Extractor v2 学習対象質問の読み込み
bridge_seen_q = set()
if os.path.exists(PD8["BRIDGE_TR_CACHE"]):
    for l in open(PD8["BRIDGE_TR_CACHE"], encoding="utf-8"):
        if l.strip():
            bridge_seen_q.add(_n8(json.loads(l).get("question", "")))
print("[paired-v8] Bridge v2 学習済質問 %d 件をリーク遮断対象に登録" % len(bridge_seen_q))

# clean_reader_v7 のホールドアウト 150 問を学習対象から除外
v7_holdout_rows = []
holdout_q_set, holdout_id_set = set(), set()
if os.path.exists(PD8["V7_HOLDOUT_PATH"]):
    for l in open(PD8["V7_HOLDOUT_PATH"], encoding="utf-8"):
        if l.strip():
            hr = json.loads(l)
            v7_holdout_rows.append(hr)
            holdout_id_set.add(hr["id"])
            holdout_q_set.add(_n8(hr["question"]))
print("[paired-v8] clean_v7 独立ホールドアウト %d 問を学習対象から完全除外" % len(v7_holdout_rows))


def _load_jemhop_comp_only():
    # JEMHopQA compositional を v5_balanced10 で取得
    rows = json.load(open("/content/JEMHopQA/corpus_ver1.2/train_ver1.2.json", encoding="utf-8"))
    items = []
    for i, r in enumerate(rows):
        if r.get("type") != "compositional":
            continue
        ans = str(r["answer"]).strip()
        if not ans or ans in YESNO8:
            continue
        der = [d for d in r.get("derivations", []) if isinstance(d, list) and len(d) >= 3]
        gold = list(dict.fromkeys(str(d[0]).strip() for d in der if str(d[0]).strip()))
        final = [str(d[0]).strip() for d in der
                 if any(_n8(o) == _n8(ans) for o in (d[2] if isinstance(d[2], list) else [d[2]]))]
        items.append({
            "id": "jemhop-comp-%s" % r.get("qid", i),
            "source": "jemhop_comp",
            "type": "compositional",
            "search_mode": "v5",
            "question": r["question"],
            "answers": [ans],
            "gold_titles": gold,
            "final_titles": list(dict.fromkeys(final)),
        })
    return items


def _load_synth_v3_and_v2():
    v3_items, v2_items = [], []
    seen_ba = set()
    b_cnt = Counter()

    # 1. Question Writer 合成データ
    assert os.path.exists(PD8["SYNTH_V3"]), "synth_comp_v3_writer.jsonl が見つからない"
    v3_rows = [json.loads(l) for l in open(PD8["SYNTH_V3"], encoding="utf-8") if l.strip()]
    random.Random(PD8["SEED"]).shuffle(v3_rows)
    v3_rows.sort(key=lambda r: (1 if _n8(r["question"]) in bridge_seen_q else 0))
    for r in v3_rows:
        if len(v3_items) >= PD8["SYNTH_V3_MAX"]:
            break
        q = r["question"]
        if _n8(q) in holdout_q_set:
            continue
        b = r.get("bridge_entity") or (r["final_titles"][0] if r.get("final_titles") else "")
        if not b or title_specificity(b)[0] >= V5["B_MAX_TITLE_DF"]:
            continue
        ba = (_n8(b), _n8(r["answer"]))
        if ba in seen_ba or b_cnt[b] >= 3:
            continue
        seen_ba.add(ba)
        b_cnt[b] += 1
        mode = "v5" if _n8(q) in bridge_seen_q else "v8"
        v3_items.append({
            "id": "v3-" + r["id"],
            "source": "synth_comp_v3",
            "type": "compositional",
            "search_mode": mode,
            "question": q,
            "answers": [r["answer"]],
            "gold_titles": r["gold_titles"],
            "final_titles": r["final_titles"],
            "bridge_entity": b,
            "bridge_surface": r.get("bridge_surface", ""),
            "subquery": r.get("subquery", ""),
        })

    # 2. 0-shot 合成データ（synth_comp_v2）
    if os.path.exists(PD8["SYNTH_V2"]):
        v2_rows = [json.loads(l) for l in open(PD8["SYNTH_V2"], encoding="utf-8") if l.strip()]
        random.Random(PD8["SEED"] + 10).shuffle(v2_rows)
        for r in v2_rows:
            if len(v2_items) >= PD8["SYNTH_V2_MAX"]:
                break
            if r["id"] in holdout_id_set or _n8(r["question"]) in holdout_q_set:
                continue
            b = r.get("bridge_entity") or (r["final_titles"][0] if r.get("final_titles") else "")
            if not b or title_specificity(b)[0] >= V5["B_MAX_TITLE_DF"]:
                continue
            ba = (_n8(b), _n8(r["answer"]))
            if ba in seen_ba:
                continue
            seen_ba.add(ba)
            v2_items.append({
                "id": "v2-" + r["id"],
                "source": "synth_comp_v2",
                "type": "compositional",
                "search_mode": "v8",
                "question": r["question"],
                "answers": [r["answer"]],
                "gold_titles": r["gold_titles"],
                "final_titles": r["final_titles"],
                "bridge_entity": b,
                "bridge_surface": r.get("bridge_surface", ""),
                "subquery": r.get("subquery", ""),
            })
    print("[paired-v8] 合成2段抽出: v3=%d (v8=%d, v5=%d) | v2=%d (all v8)" % (
        len(v3_items),
        sum(1 for x in v3_items if x["search_mode"] == "v8"),
        sum(1 for x in v3_items if x["search_mode"] == "v5"),
        len(v2_items),
    ))
    return v3_items, v2_items


def _load_squad8(files, source_name, n, seed):
    by_title = {}
    for fp in sorted(files):
        for art in json.load(open(fp, encoding="utf-8")).get("data", []):
            title = str(art.get("title") or "").strip()
            if title not in CORPUS_SET8:
                continue
            for p in art.get("paragraphs", []):
                for qa in p.get("qas", []):
                    q = str(qa.get("question") or "").strip()
                    rid = "%s-%s" % (source_name, qa.get("id", len(by_title)))
                    if rid in holdout_id_set or _n8(q) in holdout_q_set:
                        continue
                    answers = list(dict.fromkeys(
                        str(a.get("text") or "").strip() for a in qa.get("answers", []) if str(a.get("text") or "").strip()
                    ))
                    if not q or not answers or len(answers[0]) > 25:
                        continue
                    by_title.setdefault(title, []).append({
                        "id": rid,
                        "source": source_name,
                        "type": source_name,
                        "search_mode": "v8",
                        "question": q,
                        "answers": answers,
                        "gold_titles": [title],
                        "final_titles": [title],
                    })
    rng = random.Random(seed)
    titles = list(by_title.keys())
    rng.shuffle(titles)
    items = []
    for round_idx in range(3):
        for t in titles:
            if len(items) >= n:
                break
            lst = by_title[t]
            if round_idx == 0:
                rng.shuffle(lst)
            if round_idx < len(lst):
                items.append(lst[round_idx])
        if len(items) >= n:
            break
    print("[paired-v8] %s 抽出: %d 問（コーパス一致記事 %d 件）" % (source_name, len(items), len(by_title)))
    return items


def _load_niilc8(n, seed):
    import xml.etree.ElementTree as ET
    items = []
    for fn in ("/content/niilc-qa/data/NIILC-ECQA2015_dev.xml", "/content/niilc-qa/data/NIILC-ECQA2015_test.xml"):
        if not os.path.exists(fn):
            continue
        tree = ET.parse(fn)
        for i, q in enumerate(tree.getroot().findall(".//question")):
            qid = q.attrib.get("id", "%s-%d" % (os.path.basename(fn), i))
            q_el = q.find("text")
            if q_el is None:
                q_el = q.find("question_text")
            qtext = (q_el.text or "").strip() if q_el is not None else ""
            ans_list = []
            for a_el in q.findall(".//answer"):
                if a_el.text and a_el.text.strip():
                    for part in a_el.text.split(";"):
                        p = part.strip()
                        if p and len(p) >= 2:
                            ans_list.append(p)
            ans_list = list(dict.fromkeys(ans_list))
            if qtext and ans_list and _n8(qtext) not in holdout_q_set:
                items.append({
                    "id": "niilc-%s" % qid,
                    "source": "niilc",
                    "type": "niilc",
                    "search_mode": "v8",
                    "question": qtext,
                    "answers": ans_list,
                    "gold_titles": [],
                    "final_titles": [],
                })
    random.Random(seed).shuffle(items)
    return items[:n]


def _choose_citation_v8(item, ctx):
    titles = [_n8(c["title"]) for c in ctx]
    titles_base = [_n8(_base8(c["title"])) for c in ctx]
    gold = {_n8(t) for t in item["gold_titles"]} | {_n8(_base8(t)) for t in item["gold_titles"]}
    final = {_n8(t) for t in item["final_titles"]} | {_n8(_base8(t)) for t in item["final_titles"]}

    def _in_set(i, s):
        return titles[i] in s or titles_base[i] in s

    if item["source"] in ("synth_comp_v3", "synth_comp_v2"):
        g_list = item["gold_titles"]
        b_surf = _n8(item.get("bridge_surface") or _base8(item.get("bridge_entity") or ""))
        hop1_set = {_n8(g_list[0]), _n8(_base8(g_list[0]))} if len(g_list) >= 1 else set()
        has_hop1 = any(
            _in_set(i, hop1_set) and (not b_surf or b_surf in _n8(ctx[i]["text"]))
            for i in range(len(ctx))
        ) if hop1_set else True
        if not has_hop1:
            return None, None, "missing_hop1_bridge"
        for ans in item["answers"]:
            a = _n8(ans)
            if not a:
                continue
            hits = [i for i, c in enumerate(ctx) if _in_set(i, final) and a in _n8(c["text"])]
            if hits:
                return ans, hits[0], "hit_both_hops"
        return None, None, "no_final_evidence"

    for ans in item["answers"]:
        a = _n8(ans)
        if not a or ans in YESNO8:
            continue
        hits = [i for i, c in enumerate(ctx) if a in _n8(c["text"])]
        if hits:
            for pref, rule in ((final, "hit_final"), (gold, "hit_gold")):
                sub = [i for i in hits if _in_set(i, pref)]
                if sub:
                    return ans, sub[0], rule
            if gold and item["source"] in ("jaquad", "jsquad", "jemhop_comp"):
                continue
            return ans, hits[0], "hit"
    return None, None, "no_evidence"


def _clear_caches8():
    for gname in ("V8B_CACHE", "V8B_SELECTIONS", "RERANK_MEMO", "V5_DEBUG"):
        if gname in globals() and isinstance(globals()[gname], dict):
            globals()[gname].clear()
    if "DENSE_RESULTS" in globals():
        for d in DENSE_RESULTS.values():
            d.clear()
    gc.collect()


# ---------------------------------------------------------------------
# 1. ローカル評価用キャッシュ作成
# ---------------------------------------------------------------------
if v7_holdout_rows and not os.path.exists(PD8["HOLDOUT_V8_CACHE"]):
    print("[paired-v8] val_holdout150 を v8_bridge_v2 で再検索中（公正比較用）...")
    h_qs = [r["question"] for r in v7_holdout_rows]
    run_v8_bridge_batch(h_qs)
    with open(PD8["HOLDOUT_V8_CACHE"], "w", encoding="utf-8") as fo:
        for r in v7_holdout_rows:
            ctx = V8B_CACHE[r["question"]]
            rec = {
                "id": r["id"],
                "type": r["type"],
                "question": r["question"],
                "answer": r["answer"],
                "gold_titles": r.get("gold_titles", []),
                "ctx_ids": [c["chunk_id"] for c in ctx],
                "ctx_titles": {str(c["chunk_id"]): c["title"] for c in ctx},
                "prompt": answer_prompt(r["question"], ctx),
            }
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
    _clear_caches8()
    print("[paired-v8] val_holdout150_v8_cache 作成完了:", len(v7_holdout_rows))

if not os.path.exists(PD8["DEV120_V8_CACHE"]):
    print("[paired-v8] dev120 を v8_bridge_v2 で検索中...")
    dev_rows = json.load(open("/content/JEMHopQA/corpus_ver1.2/dev_ver1.2.json", encoding="utf-8"))
    d_qs = [r["question"] for r in dev_rows]
    run_v8_bridge_batch(d_qs)
    with open(PD8["DEV120_V8_CACHE"], "w", encoding="utf-8") as fo:
        for i, r in enumerate(dev_rows):
            ctx = V8B_CACHE[r["question"]]
            der = [d for d in r.get("derivations", []) if isinstance(d, list) and len(d) >= 3]
            gold = list(dict.fromkeys(str(d[0]).strip() for d in der if str(d[0]).strip()))
            rec = {
                "id": "dev-%s" % r.get("qid", i),
                "type": r.get("type", "unknown"),
                "question": r["question"],
                "answer": str(r["answer"]),
                "gold_titles": gold,
                "ctx_ids": [c["chunk_id"] for c in ctx],
                "ctx_titles": {str(c["chunk_id"]): c["title"] for c in ctx},
                "prompt": answer_prompt(r["question"], ctx),
            }
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
    _clear_caches8()
    print("[paired-v8] dev120_v8_paired_cache 作成完了:", len(dev_rows))


# ---------------------------------------------------------------------
# 2. 学習データ構築（途中再開対応・逐次 flush）
# ---------------------------------------------------------------------
jemhop_items = _load_jemhop_comp_only()
v3_items, v2_items = _load_synth_v3_and_v2()
jaquad_files = glob.glob("/content/JaQuAD/data/train/jaquad_train_*.json")
assert jaquad_files, "JaQuAD のファイルが見つからない"
jaquad_items = _load_squad8(jaquad_files, "jaquad", PD8["JAQUAD_N"], PD8["SEED"] + 1)
jsquad_files = [p for p in (
    "/content/JGLUE/datasets/jsquad-v1.3/train-v1.3.json",
    "/content/JGLUE/train-v1.3.json",
) if os.path.exists(p)]
assert jsquad_files, "JSQuAD のファイルが見つからない"
jsquad_items = _load_squad8(jsquad_files[:1], "jsquad", PD8["JSQUAD_N"], PD8["SEED"] + 2)
niilc_items = _load_niilc8(PD8["NIILC_N"], PD8["SEED"] + 3)

all_items = jemhop_items + v3_items + v2_items + jaquad_items + jsquad_items + niilc_items
print("[paired-v8] 入力合計 %d 問:" % len(all_items), Counter((it["source"], it["search_mode"]) for it in all_items))

done_ids = set()
skip_out = PD8["RAW_OUT"].replace(".jsonl", "_skipped.jsonl")
for pth in (PD8["RAW_OUT"], skip_out):
    if not os.path.exists(pth):
        continue
    good = []
    with open(pth, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                done_ids.add(json.loads(line)["id"])
                good.append(line if line.endswith("\n") else line + "\n")
            except (json.JSONDecodeError, KeyError):
                pass
    with open(pth, "w", encoding="utf-8") as f:
        f.writelines(good)

todo_v5 = [it for it in all_items if it["search_mode"] == "v5" and it["id"] not in done_ids]
todo_v8 = [it for it in all_items if it["search_mode"] == "v8" and it["id"] not in done_ids]
print("[paired-v8] 作成済み %d | 残り v5=%d, v8=%d" % (len(done_ids), len(todo_v5), len(todo_v8)))


def _save_item8(it, ctx, fo, fs):
    ans, idx, rule = _choose_citation_v8(it, ctx)
    if idx is None:
        fs.write(json.dumps({"id": it["id"], "source": it["source"], "reason": rule}, ensure_ascii=False) + "\n")
        return False
    target_cid = ctx[idx]["chunk_id"]
    target_str = json.dumps({"answer": ans, "chunk_id": target_cid}, ensure_ascii=False, separators=(",", ":"))
    prompt_str = answer_prompt(it["question"], ctx)
    text = _tok8.apply_chat_template(
        [{"role": "user", "content": prompt_str}, {"role": "assistant", "content": target_str}],
        tokenize=False, enable_thinking=False
    )
    n_tok = len(_tok8(text, add_special_tokens=False)["input_ids"])
    if n_tok > PD8["MAX_TOKENS"]:
        fs.write(json.dumps({"id": it["id"], "source": it["source"], "reason": "too_long"}, ensure_ascii=False) + "\n")
        return False
    rec = {
        "id": it["id"],
        "source": it["source"],
        "type": it["type"],
        "search_mode": it["search_mode"],
        "question": it["question"],
        "answer": ans,
        "chunk_id": target_cid,
        "cite_rule": rule,
        "cite_rank": idx,
        "gold_titles": it["gold_titles"],
        "final_titles": it["final_titles"],
        "bridge_entity": it.get("bridge_entity", ""),
        "subquery": it.get("subquery", ""),
        "contexts": ctx,
        "n_tokens": n_tok,
    }
    fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return True


t0 = time.time()
acc_v5 = acc_v8 = 0

if todo_v5:
    print("[paired-v8] Phase A: リーク遮断 v5_balanced10 検索 (%d 問)..." % len(todo_v5))
    bs = 256
    for s in range(0, len(todo_v5), bs):
        batch = todo_v5[s:s + bs]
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
        with open(PD8["RAW_OUT"], "a", encoding="utf-8") as fo, open(skip_out, "a", encoding="utf-8") as fs:
            for k, it in enumerate(batch, 1):
                if _save_item8(it, retrieve_v5(it["question"]), fo, fs):
                    acc_v5 += 1
                if k % 32 == 0:
                    fo.flush()
                    fs.flush()
        _clear_caches8()
        print("[paired-v8] v5 進捗 %d / %d | 採用 %d（%.0f s）" % (
            min(s + bs, len(todo_v5)), len(todo_v5), acc_v5, time.time() - t0))

if todo_v8:
    print("[paired-v8] Phase B: 最強検索 v8_bridge_v2 検索 (%d 問)..." % len(todo_v8))
    bs = PD8["V8_BATCH"]
    for s in range(0, len(todo_v8), bs):
        batch = todo_v8[s:s + bs]
        run_v8_bridge_batch([it["question"] for it in batch])
        with open(PD8["RAW_OUT"], "a", encoding="utf-8") as fo, open(skip_out, "a", encoding="utf-8") as fs:
            for k, it in enumerate(batch, 1):
                if _save_item8(it, V8B_CACHE[it["question"]], fo, fs):
                    acc_v8 += 1
                if k % 32 == 0:
                    fo.flush()
                    fs.flush()
        _clear_caches8()
        print("[paired-v8] v8 進捗 %d / %d | 採用 %d（%.0f s）" % (
            min(s + bs, len(todo_v8)), len(todo_v8), acc_v8, time.time() - t0))

# 最終サマリ
rows_final = [json.loads(l) for l in open(PD8["RAW_OUT"], encoding="utf-8") if l.strip()]
print("\n[paired-v8] ★完了: 合計採用 %d 件（所要 %.1f 分）-> %s" % (
    len(rows_final), (time.time() - t0) / 60.0, PD8["RAW_OUT"]))
for k, v in sorted(Counter((r["source"], r["search_mode"], r["cite_rule"]) for r in rows_final).items()):
    print("  ", k, v)
print("  根拠順位分布:", sorted(Counter(r["cite_rank"] for r in rows_final).items()))
