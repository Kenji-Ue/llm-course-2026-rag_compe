import gc
import json
import re
import time
import unicodedata
from collections import defaultdict
import torch
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM

V8B = {
    "SELECTOR_MODEL": "Ketech/qwen3.5-0.8b-bridge-extractor-v2",
    "SELECTOR_REV": "36160549f7e0cf399d1ceca97ce05d7cf7d2a895",
    "TOP_PASSAGES": 6,
    "SNIPPET_CHARS": 850,
    "MAX_NEW_TOKENS": 64,
    "HEAD_K": 3,
    "HOP2_PICK": 3,
    "PROTECT_Q_ARTICLE": True,
    "V5_FALLBACK_K": 2,
    "HOP2_DENSE_K": 80,
    "HOP2_POOL_K": 60,
    "HOP2_IN_ART_BM25": 18,
    "TOTAL_MAX": 10,
    "MAX_CONTEXT_CHARS": 11500,
}

V8B_CACHE = {}
V8B_SELECTIONS = {}


def _v8b_norm(s):
    return unicodedata.normalize("NFKC", str(s)).strip()


def _v8b_move_reranker(device):
    for attr in ("model", "_model"):
        m = getattr(reranker, attr, None)
        if m is not None and hasattr(m, "to"):
            m.to(device)
            return True
    return False


def _v8b_select_passages(passages):
    picked, overflow, per_t = [], [], {}
    lim = V8B["TOP_PASSAGES"]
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


def _v8b_prompt(question, passages):
    shown = _v8b_select_passages(passages)
    p_lines = []
    for i, c in enumerate(shown, 1):
        snip = c["text"][:V8B["SNIPPET_CHARS"]].replace("\n", " ")
        p_lines.append("[%d] %s: %s" % (i, c["title"], snip))
    return (
        "質問と1段目の検索資料を読み、最終的な答えを得るために次に調べるべき2つ目の対象（Wikipedia記事名や固有名詞）と、"
        "その対象を調べるための短い検索クエリをJSONだけで返してください。\n"
        '形式: {"article":"対象名","subquery":"対象名 知りたい内容"}\n\n'
        "1段目資料:\n" + "\n".join(p_lines) + "\n\n"
        "質問: " + question
    )


def _v8b_parse(raw):
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        try:
            obj = json.loads(m.group(0)) if m else None
        except json.JSONDecodeError:
            obj = None
    if not isinstance(obj, dict):
        return {"valid": False, "article": "", "subquery": ""}
    raw_art = obj.get("article")
    raw_sub = obj.get("subquery")
    art = str(raw_art).strip() if isinstance(raw_art, (str, int, float)) else ""
    subq = str(raw_sub).strip() if isinstance(raw_sub, (str, int, float)) else ""
    if not art and not subq:
        return {"valid": False, "article": "", "subquery": ""}
    if not subq or len(subq) > 120:
        subq = art
    return {"valid": True, "article": art, "subquery": subq}


def _v8b_lookup_titles(article):
    k = _v8b_norm(article)
    if not k:
        return []
    if k in CHUNKS_OF:
        return [k]
    cands = set()
    if k in SURFACE:
        cands |= SURFACE[k]
    else:
        for _, ts in match_titles(k, SURFACE):
            cands |= ts
    return sorted(cands, key=lambda x: (len(x), x))[:3]


def _v8b_stage_a(query):
    saved_b, saved_q = V5["B_MAX_ARTICLES"], V5["Q_MAX_ARTICLES"]
    V5["B_MAX_ARTICLES"] = 0
    V5["Q_MAX_ARTICLES"] = max(saved_q, 3)
    try:
        ctx = retrieve_v5(query)
    finally:
        V5["B_MAX_ARTICLES"] = saved_b
        V5["Q_MAX_ARTICLES"] = saved_q
    return ctx


def _v8b_stage_c_one(query, stage_a_ctx, sel):
    if not sel.get("valid"):
        return retrieve_v5(query)

    # Stage C: 2段目検索と統合
    head_k = V8B["HEAD_K"]
    stage_a_ids = [c["chunk_id"] for c in stage_a_ctx]
    head_set = set(stage_a_ids[:head_k])
    head_titles = {c["title"] for c in stage_a_ctx[:head_k]}

    art = sel["article"]
    subq = sel["subquery"] or query
    hop2_cands = []

    art_titles = _v8b_lookup_titles(art)
    if art_titles:
        lex_sub = bm25_subset_scores(subq, [c for t in art_titles if is_long(t) for c in CHUNKS_OF[t]]) if bm25 else None
        for t in art_titles:
            cids = CHUNKS_OF.get(t, [])
            if not is_long(t) or lex_sub is None:
                c_list = cids[:max(V5["FULL_ARTICLE_MAX"], 1)]
            else:
                top = sorted(cids, key=lambda c: (-lex_sub.get(c, 0.0), c))[:V8B["HOP2_IN_ART_BM25"]]
                c_list = list(dict.fromkeys(cids[:V5["HEAD_CHUNKS"]] + top))
            hop2_cands.extend(c_list)

    # subquery で BM25 + Ruri ハイブリッド再検索
    sub_lists = {}
    for name in RETRIEVERS:
        if name == "bm25":
            sub_lists[name] = SEARCHERS[name](subq)[:V8B["HOP2_DENSE_K"]]
        elif name in DENSE_RESULTS and subq in DENSE_RESULTS[name]:
            sub_lists[name] = DENSE_RESULTS[name][subq][:V8B["HOP2_DENSE_K"]]
    if sub_lists:
        hop2_cands.extend(fuse(sub_lists)[:V8B["HOP2_POOL_K"]])

    hop2_todo = [c for c in dict.fromkeys(hop2_cands) if c not in head_set]
    hop2_pick = []
    if hop2_todo:
        sc = ScoreCache(subq)
        sc.ensure(hop2_todo)
        ranked = sorted(hop2_todo, key=lambda c: (-sc.score[c], c))
        if art_titles:
            art_cid_set = {c for t in art_titles for c in CHUNKS_OF.get(t, [])}
            art_best = [c for c in ranked if c in art_cid_set]
            if art_best:
                hop2_pick.append(art_best[0])
        for c in ranked:
            if len(hop2_pick) >= V8B["HOP2_PICK"]:
                break
            if c not in hop2_pick:
                hop2_pick.append(c)

    q_protect_ids = []
    if V8B.get("PROTECT_Q_ARTICLE", True):
        picked_cids = set(stage_a_ids[:head_k]) | set(hop2_pick)
        q_surf_titles = set()
        for _, ts in match_titles(query, SURFACE):
            for t in sorted(ts, key=lambda x: (len(x), x))[:2]:
                if title_specificity(t)[0] < V5["B_MAX_TITLE_DF"]:
                    q_surf_titles.add(t)
        missing_q = q_surf_titles - head_titles
        if missing_q:
            for c in stage_a_ctx[head_k:]:
                if c["title"] in missing_q and c["chunk_id"] not in picked_cids:
                    q_protect_ids.append(c["chunk_id"])
                    break

    v5_fb = []
    if V8B["V5_FALLBACK_K"] > 0:
        v5_ctx = retrieve_v5(query)
        used = set(stage_a_ids[:head_k]) | set(hop2_pick) | set(q_protect_ids) | set(stage_a_ids[:7])
        v5_fb = [c["chunk_id"] for c in v5_ctx if c["chunk_id"] not in used][:V8B["V5_FALLBACK_K"]]

    final_ids = list(dict.fromkeys(
        stage_a_ids[:head_k] + hop2_pick + q_protect_ids + v5_fb + stage_a_ids[head_k:]
    ))[:V8B["TOTAL_MAX"]]

    chunk_map = {c["chunk_id"]: c for c in stage_a_ctx}
    need = [cid for cid in final_ids if cid not in chunk_map]
    if need:
        for c in get_chunks(need):
            chunk_map[c["chunk_id"]] = c
    contexts, chars = [], 0
    for cid in final_ids:
        c = chunk_map[cid]
        if contexts and chars + len(c["text"]) > V8B["MAX_CONTEXT_CHARS"]:
            break
        contexts.append({"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]})
        chars += len(c["text"])
    return contexts


def run_v8_bridge_batch(queries):
    assert len(V8B["SELECTOR_REV"]) == 40, "V8B['SELECTOR_REV'] に 40文字の revision を設定すること"
    queries = list(dict.fromkeys(queries))
    todo = [q for q in queries if q not in V8B_CACHE]
    if not todo:
        return

    t0 = time.time()
    print("[v8-bridge] Stage A 開始: %d 問" % len(todo))
    moved_a = _v8b_move_reranker("cpu")
    gc.collect()
    torch.cuda.empty_cache()
    ensure_dense(todo)
    if moved_a:
        _v8b_move_reranker("cuda")

    stage_a_map = {}
    for i, q in enumerate(todo):
        stage_a_map[q] = _v8b_stage_a(q)
        if (i + 1) % 100 == 0 or (i + 1) == len(todo):
            print("[v8-bridge] Stage A: %d / %d（%.0f s）" % (i + 1, len(todo), time.time() - t0))

    # Stage B: Bridge Extractor v2 一括推論・GPU 解放
    t1 = time.time()
    print("[v8-bridge] Stage B（全問一律 Bridge Extractor v2）開始: %s" % V8B["SELECTOR_MODEL"])
    moved_b = _v8b_move_reranker("cpu")
    gc.collect()
    torch.cuda.empty_cache()

    ptok = AutoTokenizer.from_pretrained(V8B["SELECTOR_MODEL"], revision=V8B["SELECTOR_REV"])
    _cfg = AutoConfig.from_pretrained(V8B["SELECTOR_MODEL"], revision=V8B["SELECTOR_REV"])
    if hasattr(_cfg, "get_text_config"):
        _cfg = _cfg.get_text_config()
    pmodel = None
    try:
        pmodel = AutoModelForCausalLM.from_pretrained(
            V8B["SELECTOR_MODEL"], revision=V8B["SELECTOR_REV"], config=_cfg, torch_dtype=torch.float16
        ).to("cuda").eval()
        for i, q in enumerate(todo):
            prompt = _v8b_prompt(q, stage_a_map[q])
            text = ptok.apply_chat_template([{"role": "user", "content": prompt}],
                                            tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inp = ptok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
            with torch.inference_mode():
                out = pmodel.generate(**inp, max_new_tokens=V8B["MAX_NEW_TOKENS"], do_sample=False,
                                      pad_token_id=ptok.eos_token_id)
            raw = ptok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            V8B_SELECTIONS[q] = _v8b_parse(raw)
            if (i + 1) % 100 == 0 or (i + 1) == len(todo):
                print("[v8-bridge] Stage B: %d / %d（%.0f s）" % (i + 1, len(todo), time.time() - t1))
    finally:
        del pmodel, ptok
        gc.collect()
        torch.cuda.empty_cache()
        if moved_b:
            _v8b_move_reranker("cuda")
    print("[v8-bridge] Stage B 完了・検索用 LLM を解放（%.0f s）" % (time.time() - t1))

    # Stage C: 再検索・再リランク・統合
    t2 = time.time()
    subqueries = [V8B_SELECTIONS[q]["subquery"] for q in todo
                  if V8B_SELECTIONS[q].get("valid") and V8B_SELECTIONS[q]["subquery"]]
    print("[v8-bridge] Stage C 開始: 有効選択 %d / %d 問" % (len(subqueries), len(todo)))
    if subqueries:
        moved_c = _v8b_move_reranker("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        ensure_dense(subqueries)
        if moved_c:
            _v8b_move_reranker("cuda")
    for i, q in enumerate(todo):
        V8B_CACHE[q] = _v8b_stage_c_one(q, stage_a_map[q], V8B_SELECTIONS[q])
        if (i + 1) % 100 == 0 or (i + 1) == len(todo):
            print("[v8-bridge] Stage C: %d / %d（%.0f s）" % (i + 1, len(todo), time.time() - t2))
    print("[v8-bridge] 全工程完了（合計 %.0f s）" % (time.time() - t0))


def retrieve_v8_bridge(query):
    if query not in V8B_CACHE:
        run_v8_bridge_batch([query])
    return V8B_CACHE[query]


retrieve = retrieve_v8_bridge
print("[v8-bridge] retrieve を v8_bridge（分類器全廃・全問一律2段検索）に差し替えた")
if TARGET_QUESTIONS and len(V8B["SELECTOR_REV"]) == 40:
    run_v8_bridge_batch([q["question"] for q in TARGET_QUESTIONS])
