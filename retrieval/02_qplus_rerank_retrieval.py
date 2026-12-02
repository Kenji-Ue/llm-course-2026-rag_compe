import gc
import json
import re
import time
import unicodedata
import torch
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM

V9 = {
    "SELECTOR_MODEL": "Ketech/qwen3.5-0.8b-bridge-extractor-v2",
    "SELECTOR_REV": "36160549f7e0cf399d1ceca97ce05d7cf7d2a895",
    "TOP_PASSAGES": 6,
    "SNIPPET_CHARS": 850,
    "MAX_NEW_TOKENS": 64,
    "HOP2_DENSE_K": 80,
    "HOP2_POOL_K": 50,
    "HOP2_IN_ART_BM25": 16,
    "MAX_RERANK_POOL": 75,
    "KEEP_V5_FALLBACK": True,
    "PROTECT_CMP_Q": True,
    "TOTAL_MAX": 10,
    "MAX_CONTEXT_CHARS": 11500,
}

V9_CACHE = {}
V9_SELECTIONS = {}
_PAREN_V9 = re.compile(r"\s*[\(（][^\)）]*[\)）]$")


def _v9_norm(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(s))).lower()


def _v9_base(t):
    return _PAREN_V9.sub("", unicodedata.normalize("NFKC", str(t))).strip()


def _v9_move_reranker(device):
    for attr in ("model", "_model"):
        m = getattr(reranker, attr, None)
        if m is not None and hasattr(m, "to"):
            m.to(device)
            return True
    return False


def _v9_select_passages(passages):
    picked, overflow, per_t = [], [], {}
    lim = V9["TOP_PASSAGES"]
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


def _v9_prompt(question, passages):
    shown = _v9_select_passages(passages)
    p_lines = ["[%d] %s: %s" % (i, c["title"], c["text"][:V9["SNIPPET_CHARS"]].replace("\n", " "))
               for i, c in enumerate(shown, 1)]
    return (
        "質問と1段目の検索資料を読み、最終的な答えを得るために次に調べるべき2つ目の対象（Wikipedia記事名や固有名詞）と、"
        "その対象を調べるための短い検索クエリをJSONだけで返してください。\n"
        '形式: {"article":"対象名","subquery":"対象名 知りたい内容"}\n\n'
        "1段目資料:\n" + "\n".join(p_lines) + "\n\n"
        "質問: " + question
    )


def _v9_parse(raw):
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
    return {"valid": True, "article": art, "subquery": subq if len(subq) <= 120 else art}


def _v9_lookup_titles(article):
    k = unicodedata.normalize("NFKC", str(article)).strip()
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


def _v9_stage_a(query):
    saved_b, saved_q = V5["B_MAX_ARTICLES"], V5["Q_MAX_ARTICLES"]
    V5["B_MAX_ARTICLES"] = 0
    V5["Q_MAX_ARTICLES"] = max(saved_q, 3)
    try:
        ctx = retrieve_v5(query)
    finally:
        V5["B_MAX_ARTICLES"] = saved_b
        V5["Q_MAX_ARTICLES"] = saved_q
    return ctx


def _v9_make_qplus(question, stage_a_ctx, sel):
    # 抽出対象が元質問に未出現の場合のみ拡張クエリを作成
    if not sel.get("valid"):
        return None, False
    art = sel.get("article", "").strip()
    if not art:
        return None, False
    art_n, art_b, q_n = _v9_norm(art), _v9_norm(_v9_base(art)), _v9_norm(question)
    if len(art_b) < 2 or art_n in q_n or art_b in q_n:
        return None, False
    # Stage A 本文出現またはコーパス実在を確認
    shown = _v9_select_passages(stage_a_ctx)
    shown_txt = _v9_norm(" ".join(c["title"] + " " + c["text"][:V9["SNIPPET_CHARS"]] for c in shown))
    in_shown = (art_n in shown_txt) or (art_b in shown_txt)
    has_corp = bool(_v9_lookup_titles(art))
    if not (in_shown or has_corp):
        return None, False
    return (question.strip() + " " + art), True


def _v9_stage_c_one(query, stage_a_ctx, sel, q_plus, triggered):
    if not triggered or not q_plus:
        # 非発動時は辞書ベース 10 件構成を返す
        saved_mc = V5["MAX_CONTEXT_CHARS"]
        V5["MAX_CONTEXT_CHARS"] = V9["MAX_CONTEXT_CHARS"]
        try:
            return retrieve_v5(query)
        finally:
            V5["MAX_CONTEXT_CHARS"] = saved_mc

    # 発動時: 拡張クエリで再検索・一括再リランク
    art = sel["article"]
    pool_ids = [c["chunk_id"] for c in stage_a_ctx]

    # 1. 抽出した2つ目の記事のチャンク群（先頭2チャンク＋記事内 q_plus BM25 上位）
    art_titles = _v9_lookup_titles(art)
    if art_titles:
        lex_sub = bm25_subset_scores(q_plus, [c for t in art_titles if is_long(t) for c in CHUNKS_OF[t]]) if bm25 else None
        for t in art_titles:
            cids = CHUNKS_OF.get(t, [])
            if not is_long(t) or lex_sub is None:
                pool_ids.extend(cids[:max(V5["FULL_ARTICLE_MAX"], 1)])
            else:
                top = sorted(cids, key=lambda c: (-lex_sub.get(c, 0.0), c))[:V9["HOP2_IN_ART_BM25"]]
                pool_ids.extend(list(dict.fromkeys(cids[:V5["HEAD_CHUNKS"]] + top)))

    # 2. 辞書ベース 10 件構成の候補をプールへ追加
    if V9.get("KEEP_V5_FALLBACK", True):
        pool_ids.extend([c["chunk_id"] for c in retrieve_v5(query)])

    # 3. q_plus（「質問＋名前」）による BM25 + Ruri ハイブリッド 2回目検索
    sub_lists = {}
    for name in RETRIEVERS:
        if name == "bm25":
            sub_lists[name] = SEARCHERS[name](q_plus)[:V9["HOP2_DENSE_K"]]
        elif name in DENSE_RESULTS and q_plus in DENSE_RESULTS[name]:
            sub_lists[name] = DENSE_RESULTS[name][q_plus][:V9["HOP2_DENSE_K"]]
    if sub_lists:
        pool_ids.extend(fuse(sub_lists)[:V9["HOP2_POOL_K"]])

    # 重複除去後に拡張クエリで一括再リランク
    pool_ids = list(dict.fromkeys(pool_ids))[:V9["MAX_RERANK_POOL"]]
    sc = ScoreCache(q_plus)
    sc.ensure(pool_ids)
    ranked = sorted(pool_ids, key=lambda c: (-sc.score[c], c))
    final_ids = ranked[:V9["TOTAL_MAX"]]

    if V9.get("PROTECT_CMP_Q", True):
        top_titles = {sc.chunk[cid]["title"] for cid in final_ids}
        q_surf_titles = set()
        for _, ts in match_titles(query, SURFACE):
            for t in sorted(ts, key=lambda x: (len(x), x))[:2]:
                if title_specificity(t)[0] < V5["B_MAX_TITLE_DF"]:
                    q_surf_titles.add(t)
        missing_q = q_surf_titles - top_titles
        if missing_q:
            for cid in ranked[V9["TOTAL_MAX"]:]:
                if sc.chunk[cid]["title"] in missing_q:
                    final_ids = final_ids[:-1] + [cid]
                    break

    contexts, chars = [], 0
    for cid in final_ids:
        c = sc.chunk[cid]
        if contexts and chars + len(c["text"]) > V9["MAX_CONTEXT_CHARS"]:
            break
        contexts.append({"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]})
        chars += len(c["text"])
    return contexts


def run_v9_qplus_batch(queries):
    assert len(V9["SELECTOR_REV"]) == 40, "V9['SELECTOR_REV'] に 40文字の revision を設定すること"
    queries = list(dict.fromkeys(queries))
    todo = [q for q in queries if q not in V9_CACHE]
    if not todo:
        return

    t0 = time.time()
    print("[v9-qplus] Stage A 開始: %d 問" % len(todo))
    moved_a = _v9_move_reranker("cpu")
    gc.collect()
    torch.cuda.empty_cache()
    ensure_dense(todo)
    if moved_a:
        _v9_move_reranker("cuda")

    stage_a_map = {}
    for i, q in enumerate(todo):
        stage_a_map[q] = _v9_stage_a(q)
        if (i + 1) % 100 == 0 or (i + 1) == len(todo):
            print("[v9-qplus] Stage A: %d / %d（%.0f s）" % (i + 1, len(todo), time.time() - t0))

    # Stage B: Bridge Extractor v2 一括推論・GPU 解放
    t1 = time.time()
    print("[v9-qplus] Stage B 開始: %s" % V9["SELECTOR_MODEL"])
    moved_b = _v9_move_reranker("cpu")
    gc.collect()
    torch.cuda.empty_cache()

    ptok = AutoTokenizer.from_pretrained(V9["SELECTOR_MODEL"], revision=V9["SELECTOR_REV"])
    _cfg = AutoConfig.from_pretrained(V9["SELECTOR_MODEL"], revision=V9["SELECTOR_REV"])
    if hasattr(_cfg, "get_text_config"):
        _cfg = _cfg.get_text_config()
    pmodel = None
    try:
        pmodel = AutoModelForCausalLM.from_pretrained(
            V9["SELECTOR_MODEL"], revision=V9["SELECTOR_REV"], config=_cfg, torch_dtype=torch.float16
        ).to("cuda").eval()
        for i, q in enumerate(todo):
            prompt = _v9_prompt(q, stage_a_map[q])
            text = ptok.apply_chat_template([{"role": "user", "content": prompt}],
                                            tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inp = ptok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
            with torch.inference_mode():
                out = pmodel.generate(**inp, max_new_tokens=V9["MAX_NEW_TOKENS"], do_sample=False,
                                      pad_token_id=ptok.eos_token_id)
            raw = ptok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            V9_SELECTIONS[q] = _v9_parse(raw)
            if (i + 1) % 100 == 0 or (i + 1) == len(todo):
                print("[v9-qplus] Stage B: %d / %d（%.0f s）" % (i + 1, len(todo), time.time() - t1))
    finally:
        del pmodel, ptok
        gc.collect()
        torch.cuda.empty_cache()
        if moved_b:
            _v9_move_reranker("cuda")
    print("[v9-qplus] Stage B 完了・検索用 LLM を解放（%.0f s）" % (time.time() - t1))

    # Stage C: 拡張クエリによる再検索・一括再リランク
    t2 = time.time()
    qplus_map = {}
    qplus_list = []
    for q in todo:
        qp, trig = _v9_make_qplus(q, stage_a_map[q], V9_SELECTIONS[q])
        qplus_map[q] = (qp, trig)
        if trig and qp:
            qplus_list.append(qp)
    print("[v9-qplus] Stage C 開始: 「質問＋名前」再リランク発動 %d / %d 問" % (len(qplus_list), len(todo)))
    if qplus_list:
        moved_c = _v9_move_reranker("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        ensure_dense(qplus_list)
        if moved_c:
            _v9_move_reranker("cuda")
    for i, q in enumerate(todo):
        qp, trig = qplus_map[q]
        V9_CACHE[q] = _v9_stage_c_one(q, stage_a_map[q], V9_SELECTIONS[q], qp, trig)
        if (i + 1) % 100 == 0 or (i + 1) == len(todo):
            print("[v9-qplus] Stage C: %d / %d（%.0f s）" % (i + 1, len(todo), time.time() - t2))
    print("[v9-qplus] 全工程完了（合計 %.0f s）" % (time.time() - t0))


def retrieve_v9_qplus(query):
    if query not in V9_CACHE:
        run_v9_qplus_batch([query])
    return V9_CACHE[query]


retrieve = retrieve_v9_qplus
print("[v9-qplus] retrieve を v9_qplus_rerank（「質問＋名前」2段検索＆元Ruri一括再リランク）に差し替えた")
if TARGET_QUESTIONS and len(V9["SELECTOR_REV"]) == 40:
    run_v9_qplus_batch([q["question"] for q in TARGET_QUESTIONS])
