import glob
import json
import os
import random
import re
import subprocess
import time
import unicodedata
from collections import Counter

CD7 = {
    "OUT_DIR": WORK_DIR + "/clean_v7_data",
    "RAW_OUT": WORK_DIR + "/clean_v7_data/clean_v7_raw.jsonl",
    "SYNTH_V2": WORK_DIR + "/synth_multihop/synth_comp_v2_clean.jsonl",
    "PLANNER_TRAIN_RAW": WORK_DIR + "/v6_planner/planner_train_raw.jsonl",
    "SYNTH_N": 2000,
    "JAQUAD_N": 1500,
    "JSQUAD_N": 1500,
    "NIILC_N": 800,
    "V6_BATCH": 128,
    "MAX_TOKENS": 16384,
    "SEED": 20261127,
    "TOKENIZER": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
}
YESNO7 = {"はい", "いいえ", "yes", "no", "YES", "NO", "Yes", "No"}
_PAREN7 = re.compile(r"\s*[\(（][^\)）]*[\)）]$")


def _n7(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(s))).lower()


def _base7(t):
    return _PAREN7.sub("", unicodedata.normalize("NFKC", str(t))).strip()


def _ensure_repo(url, dst):
    if not os.path.exists(dst):
        print("[clean-v7] 取得中:", url, "->", dst)
        subprocess.run(["git", "clone", "--depth", "1", url, dst], check=True)


# 1. 学習用データセットを取得
_ensure_repo("https://github.com/aiishii/JEMHopQA", "/content/JEMHopQA")
_ensure_repo("https://github.com/SkelterLabsInc/JaQuAD", "/content/JaQuAD")
_ensure_repo("https://github.com/yahoojapan/JGLUE", "/content/JGLUE")
_ensure_repo("https://github.com/mynlp/niilc-qa", "/content/niilc-qa")


def _load_jemhop_v7():
    path = "/content/JEMHopQA/corpus_ver1.2/train_ver1.2.json"
    rows = json.load(open(path, encoding="utf-8"))
    items = []
    for i, r in enumerate(rows):
        ans = str(r["answer"])
        der = [d for d in r.get("derivations", []) if isinstance(d, list) and len(d) >= 3]
        gold = list(dict.fromkeys(str(d[0]).strip() for d in der if str(d[0]).strip()))
        final = [str(d[0]).strip() for d in der
                 if any(_n7(o) == _n7(ans) for o in (d[2] if isinstance(d[2], list) else [d[2]]))]
        items.append({
            "id": "jemhop-%s" % r.get("qid", i),
            "source": "jemhop",
            "type": r.get("type", "unknown"),
            "search_mode": "v5",
            "question": r["question"],
            "answers": [ans],
            "gold_titles": gold,
            "final_titles": list(dict.fromkeys(final)),
        })
    return items


def _load_synth_v2(n, seed):
    assert os.path.exists(CD7["SYNTH_V2"]), (
        "synth_comp_v2_clean.jsonl が見つからない (%s)。先に 01_synth_qa_zero_shot.py を実行すること" % CD7["SYNTH_V2"]
    )
    rows = [json.loads(l) for l in open(CD7["SYNTH_V2"], encoding="utf-8") if l.strip()]
    assert len(rows) > 0, "synth_comp_v2_clean.jsonl が空"
    random.Random(seed).shuffle(rows)
    items = []
    for r in rows[:n]:
        items.append({
            "id": r["id"],
            "source": "synth_comp_v2",
            "type": "compositional",
            "search_mode": "v6",
            "question": r["question"],
            "answers": [r["answer"]],
            "gold_titles": r["gold_titles"],
            "final_titles": r["final_titles"],
            "bridge_entity": r.get("bridge_entity", ""),
            "bridge_surface": r.get("bridge_surface", ""),
            "subquery": r.get("subquery", ""),
        })
    return items


def _load_squad_style(files, source_name, n, seed, corpus_titles):
    by_title = {}
    for fp in sorted(files):
        data = json.load(open(fp, encoding="utf-8")).get("data", [])
        for art in data:
            title = str(art.get("title") or "").strip()
            if title not in corpus_titles:
                continue
            for p in art.get("paragraphs", []):
                for qa in p.get("qas", []):
                    q = str(qa.get("question") or "").strip()
                    answers = list(dict.fromkeys(
                        str(a.get("text") or "").strip() for a in qa.get("answers", []) if str(a.get("text") or "").strip()
                    ))
                    if not q or not answers or len(answers[0]) > 25:
                        continue
                    by_title.setdefault(title, []).append({
                        "id": "%s-%s" % (source_name, qa.get("id", len(by_title))),
                        "source": source_name,
                        "type": source_name,
                        "search_mode": "v6",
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
    print("[clean-v7] %s 抽出: %d 問（コーパス一致記事 %d 件）" % (source_name, len(items), len(by_title)))
    return items


def _load_niilc_v7(n, seed):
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
                        if part.strip():
                            ans_list.append(part.strip())
            ans_list = list(dict.fromkeys(ans_list))
            if qtext and ans_list:
                items.append({
                    "id": "niilc-%s" % qid,
                    "source": "niilc",
                    "type": "niilc",
                    "search_mode": "v6",
                    "question": qtext,
                    "answers": ans_list,
                    "gold_titles": [],
                    "final_titles": [],
                })
    random.Random(seed).shuffle(items)
    return items[:n]


def _choose_citation_v7(item, ctx):
    titles = [_n7(c["title"]) for c in ctx]
    titles_base = [_n7(_base7(c["title"])) for c in ctx]
    gold = {_n7(t) for t in item["gold_titles"]} | {_n7(_base7(t)) for t in item["gold_titles"]}
    final = {_n7(t) for t in item["final_titles"]} | {_n7(_base7(t)) for t in item["final_titles"]}

    def _in_set(i, s):
        return titles[i] in s or titles_base[i] in s

    if item["source"] == "synth_comp_v2":
        g_list = item["gold_titles"]
        b_surf = _n7(item.get("bridge_surface") or _base7(item.get("bridge_entity") or ""))
        hop1_set = {_n7(g_list[0]), _n7(_base7(g_list[0]))} if len(g_list) >= 1 else set()
        has_hop1 = any(
            _in_set(i, hop1_set) and (not b_surf or b_surf in _n7(ctx[i]["text"]))
            for i in range(len(ctx))
        ) if hop1_set else True
        if not has_hop1:
            return None, None, "missing_hop1_bridge"
        for ans in item["answers"]:
            a = _n7(ans)
            if not a:
                continue
            hits = [i for i, c in enumerate(ctx) if _in_set(i, final) and a in _n7(c["text"])]
            if hits:
                return ans, hits[0], "hit_both_hops"
        return None, None, "no_final_evidence"

    if item["type"] == "comparison" and item["gold_titles"]:
        g_each = [{_n7(t), _n7(_base7(t))} for t in item["gold_titles"][:2]]
        both_present = all(any(_in_set(i, gs) for i in range(len(ctx))) for gs in g_each)
        if not both_present:
            return None, None, "missing_cmp_pair"

    for ans in item["answers"]:
        a = _n7(ans)
        if not a or ans in YESNO7:
            continue
        hits = [i for i, c in enumerate(ctx) if a in _n7(c["text"])]
        if hits:
            for pref, rule in ((final, "hit_final"), (gold, "hit_gold")):
                sub = [i for i in hits if _in_set(i, pref)]
                if sub:
                    return ans, sub[0], rule
            if gold and item["source"] in ("jaquad", "jsquad"):
                continue
            return ans, hits[0], "hit"

    if item["type"] == "comparison" and gold:
        ans = item["answers"][0]
        for target in ({_n7(ans)} & gold, final, gold):
            idx = [i for i in range(len(ctx)) if _in_set(i, target)]
            if idx:
                return ans, idx[0], "comparison_gold"
    return None, None, "no_evidence"


# ---------------------------------------------------------------------
# 実行本体
# ---------------------------------------------------------------------
if TARGET_QUESTIONS:
    raise RuntimeError("本番の質問が入っている。QUESTION_LIMIT = 0 にしてから実行すること")
if "answer_prompt" not in globals():
    raise RuntimeError("[step7.1 generation-config] を先に実行すること（[step7.2] 以降は実行しない）")
if "V6" in globals():
    print("[clean-v7] V6 設定: TOP_PASSAGES=%s, SNIPPET_CHARS=%s, HOP2_DENSE_K=%s, MAX_CONTEXT_CHARS=%s" % (
        V6.get("TOP_PASSAGES"), V6.get("SNIPPET_CHARS"), V6.get("HOP2_DENSE_K"), V6.get("MAX_CONTEXT_CHARS")))

from transformers import AutoTokenizer
_tok7 = AutoTokenizer.from_pretrained(CD7["TOKENIZER"][0], revision=CD7["TOKENIZER"][1])
os.makedirs(CD7["OUT_DIR"], exist_ok=True)
CORPUS_SET = set(CHUNKS_OF.keys())

jemhop_items = _load_jemhop_v7()
synth_items = _load_synth_v2(CD7["SYNTH_N"], CD7["SEED"])

jaquad_files = glob.glob("/content/JaQuAD/data/train/jaquad_train_*.json")
assert jaquad_files, "JaQuAD のファイルが見つからない"
jaquad_items = _load_squad_style(jaquad_files, "jaquad", CD7["JAQUAD_N"], CD7["SEED"] + 1, CORPUS_SET)

jsquad_files = [p for p in (
    "/content/JGLUE/datasets/jsquad-v1.3/train-v1.3.json",
    "/content/JGLUE/train-v1.3.json",
) if os.path.exists(p)]
assert jsquad_files, "JSQuAD のファイルが見つからない"
jsquad_items = _load_squad_style(jsquad_files[:1], "jsquad", CD7["JSQUAD_N"], CD7["SEED"] + 2, CORPUS_SET)
niilc_items = _load_niilc_v7(CD7["NIILC_N"], CD7["SEED"] + 3)
assert len(jemhop_items) > 0 and len(jaquad_items) > 0 and len(jsquad_items) > 0 and len(niilc_items) > 0

planner_seen_q = set()
if os.path.exists(CD7["PLANNER_TRAIN_RAW"]):
    for l in open(CD7["PLANNER_TRAIN_RAW"], encoding="utf-8"):
        if l.strip():
            planner_seen_q.add(_n7(json.loads(l).get("question", "")))
    print("[clean-v7] Planner 既出質問 %d 件を v6 対象から自動除外" % len(planner_seen_q))

all_items = list(jemhop_items)
for lst in (synth_items, jaquad_items, jsquad_items, niilc_items):
    all_items.extend([it for it in lst if _n7(it["question"]) not in planner_seen_q])

print("[clean-v7] 入力合計 %d 問:" % len(all_items), Counter((it["source"], it["search_mode"]) for it in all_items))

# 途中再開対応（壊れた末尾行を自動修復）
done_ids = set()
skip_out = CD7["RAW_OUT"].replace(".jsonl", "_skipped.jsonl")
for pth in (CD7["RAW_OUT"], skip_out):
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
todo_v6 = [it for it in all_items if it["search_mode"] == "v6" and it["id"] not in done_ids]
print("[clean-v7] 作成済み %d | 残り v5=%d, v6=%d" % (len(done_ids), len(todo_v5), len(todo_v6)))

t0 = time.time()


def _save_item(it, ctx, fo, fs):
    ans, idx, rule = _choose_citation_v7(it, ctx)
    if idx is None:
        fs.write(json.dumps({"id": it["id"], "source": it["source"], "reason": rule}, ensure_ascii=False) + "\n")
        return False
    target_cid = ctx[idx]["chunk_id"]
    target_str = json.dumps({"answer": ans, "chunk_id": target_cid}, ensure_ascii=False, separators=(",", ":"))
    prompt_str = answer_prompt(it["question"], ctx)
    text = _tok7.apply_chat_template(
        [{"role": "user", "content": prompt_str}, {"role": "assistant", "content": target_str}],
        tokenize=False, enable_thinking=False
    )
    n_tok = len(_tok7(text, add_special_tokens=False)["input_ids"])
    if n_tok > CD7["MAX_TOKENS"]:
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


def _clear_retrieval_caches():
    if "V6_CACHE" in globals():
        V6_CACHE.clear()
    if "V6_PLANS" in globals():
        V6_PLANS.clear()
    if "RERANK_MEMO" in globals():
        RERANK_MEMO.clear()
    if "V5_DEBUG" in globals():
        V5_DEBUG.clear()
    if "DENSE_RESULTS" in globals():
        for d in DENSE_RESULTS.values():
            d.clear()


# Step 1: JEMHopQA train の検索
if todo_v5:
    print("[clean-v7] Step 1: JEMHopQA train (v5_balanced10) 開始: %d 問" % len(todo_v5))
    for s in range(0, len(todo_v5), 256):
        batch = todo_v5[s:s + 256]
        ensure_dense([it["question"] for it in batch])
        kept_b = 0
        with open(CD7["RAW_OUT"], "a", encoding="utf-8") as fo, open(skip_out, "a", encoding="utf-8") as fs:
            for j, it in enumerate(batch):
                if j % 32 == 0:
                    fo.flush()
                    fs.flush()
                ctx = retrieve_v5(it["question"])
                kept_b += int(_save_item(it, ctx, fo, fs))
        _clear_retrieval_caches()
        print("[clean-v7] v5 進捗 %d / %d（採用 %d | %.0f s）" % (
            min(s + 256, len(todo_v5)), len(todo_v5), kept_b, time.time() - t0))

# Step 2: synth_comp_v2 / JaQuAD / JSQuAD / NIILC のバッチ検索
if todo_v6:
    print("[clean-v7] Step 2: 未知データ群 (v6 / v6.4設定) 開始: %d 問" % len(todo_v6))
    for s in range(0, len(todo_v6), CD7["V6_BATCH"]):
        batch = todo_v6[s:s + CD7["V6_BATCH"]]
        run_v6_batch([it["question"] for it in batch])
        kept_b = 0
        with open(CD7["RAW_OUT"], "a", encoding="utf-8") as fo, open(skip_out, "a", encoding="utf-8") as fs:
            for j, it in enumerate(batch):
                if j % 32 == 0:
                    fo.flush()
                    fs.flush()
                ctx = V6_CACHE.get(it["question"]) or retrieve_v6(it["question"])
                kept_b += int(_save_item(it, ctx, fo, fs))
        _clear_retrieval_caches()
        print("[clean-v7] v6 進捗 %d / %d（バッチ採用 %d/%d | %.0f s）" % (
            min(s + CD7["V6_BATCH"], len(todo_v6)), len(todo_v6), kept_b, len(batch), time.time() - t0))

# 完了サマリー
kept_cnt = Counter()
for line in open(CD7["RAW_OUT"], encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        kept_cnt[(r["source"], r["type"], r["cite_rule"])] += 1
print("\n[clean-v7] ★全工程完了（合計 %.1f 分）: %s（採用計 %d 件）" % (
    (time.time() - t0) / 60.0, CD7["RAW_OUT"], sum(kept_cnt.values())))
for k, v in sorted(kept_cnt.items()):
    print("   ", k, v)
