import pickle
import unicodedata
from collections import defaultdict

V5 = {
    "K1": 3,
    "Q_MAX_ARTICLES": 2,
    "Q_PER_ARTICLE": 2,
    "Q_CANDIDATE_SURFACES": 6,
    "Q_MAX_PER_SURFACE": 3,
    "B_SOURCE_PASSAGES": 5,
    "B_Q_SOURCE_PASSAGES": 4,
    "B_MAX_ARTICLES": 3,
    "B_PER_ARTICLE": 1,
    "B_CANDIDATE_ARTICLES": 10,
    "B_MAX_TITLE_DF": 50000,
    "Q_MIN_STAGE1_RANK": 60,
    "B_MIN_STAGE1_RANK": 80,
    "HEAD_CHUNKS": 2,
    "IN_ARTICLE_BM25": 18,
    "FULL_ARTICLE_MAX": 22,
    "TOTAL_MAX": 10,
    "MAX_CONTEXT_CHARS": 8500,
    "ORDER": "score",
    "MIN_TITLE_LEN": 2,
    "MAX_TITLE_LEN": 40,
    "BOUNDARY_CHECK": True,
    "RERANK_BATCH": 16,
}
V5_DEFAULT = dict(V5)
V4 = V5

V5_PRESETS = {
    "v5_balanced10": dict(K1=3, Q_MAX_ARTICLES=2, Q_PER_ARTICLE=2, B_MAX_ARTICLES=3, B_PER_ARTICLE=1,
                          TOTAL_MAX=10, MAX_CONTEXT_CHARS=8500),
    "v5_balanced12": dict(K1=4, Q_MAX_ARTICLES=2, Q_PER_ARTICLE=2, B_MAX_ARTICLES=4, B_PER_ARTICLE=1,
                          TOTAL_MAX=12, MAX_CONTEXT_CHARS=9500),
    "v5_mid10": dict(K1=3, Q_MAX_ARTICLES=3, Q_PER_ARTICLE=2, B_MAX_ARTICLES=2, B_PER_ARTICLE=1,
                     TOTAL_MAX=10, MAX_CONTEXT_CHARS=8500),
    "v5_tight8": dict(K1=2, Q_MAX_ARTICLES=2, Q_PER_ARTICLE=2, B_MAX_ARTICLES=2, B_PER_ARTICLE=1,
                      TOTAL_MAX=8, MAX_CONTEXT_CHARS=7500),
}


def use_preset(name):
    V5.clear()
    V5.update(V5_DEFAULT, **V5_PRESETS[name])
    print("[v5] preset:", name, V5_PRESETS[name])


TITLE_INDEX_CACHE = WORK_DIR + "/title_index_v1.pkl"
V5_DEBUG = {}
V4_DEBUG = V5_DEBUG

if reranker is None:
    raise RuntimeError("v5 はリランカーが必要。USE_RERANKER = True にすること")
if "retrieve" in globals() and getattr(retrieve, "__name__", "") not in ("retrieve_v4", "retrieve_v5"):
    retrieve_prev = retrieve
    print("[v5] 既存の retrieve を retrieve_prev として残した（開発データでの比較用）")
reranker.spec = dict(reranker.spec, batch_size=V5["RERANK_BATCH"])


# ---------------------------------------------------------------------
# タイトル辞書: title -> [chunk_id, ...]（ファイル内の順＝記事内の順）
# ---------------------------------------------------------------------
def norm(s):
    return unicodedata.normalize("NFKC", s).strip()


def build_title_index():
    if os.path.exists(TITLE_INDEX_CACHE):
        with open(TITLE_INDEX_CACHE, "rb") as f:
            return pickle.load(f)
    t0 = time.time()
    chunks_of = defaultdict(list)
    for name in CHUNK_FILES:
        with open(os.path.join(CHUNKS_DIR, name), encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                chunks_of[c["title"]].append(c["chunk_id"])
    for t in chunks_of:
        chunks_of[t].sort()
    index = {"chunks_of": dict(chunks_of)}
    with open(TITLE_INDEX_CACHE, "wb") as f:
        pickle.dump(index, f)
    print("[v5] タイトル辞書を作成: %d 記事（%.0f s）" % (len(chunks_of), time.time() - t0))
    return index


_STOP_TITLE = re.compile(r"^[0-9０-９]+(年|月|日|世紀|年代)?$")
_PAREN = re.compile(r"\s*[\(（][^\)）]*[\)）]$")


def build_surface_map(titles):
    surface = defaultdict(set)
    for t in titles:
        n = norm(t)
        keys = {n, _PAREN.sub("", n)}
        for k in keys:
            if V5["MIN_TITLE_LEN"] <= len(k) <= V5["MAX_TITLE_LEN"] and not _STOP_TITLE.match(k):
                surface[k].add(t)
    return dict(surface)


_SUDACHI_A = None


def token_boundaries(text):
    global _SUDACHI_A
    try:
        from sudachipy import Dictionary, Tokenizer
    except ImportError:
        return None
    if _SUDACHI_A is None:
        _SUDACHI_A = Dictionary().create()
    bounds = {0, len(text)}
    for m in _SUDACHI_A.tokenize(text, Tokenizer.SplitMode.A):
        bounds.add(m.begin())
        bounds.add(m.end())
    return bounds


def match_titles(text, surface, max_len=None):
    text = norm(text)
    max_len = max_len or V5["MAX_TITLE_LEN"]
    bounds = token_boundaries(text) if V5["BOUNDARY_CHECK"] else None
    out, i, n = [], 0, len(text)
    while i < n:
        if bounds is not None and i not in bounds:
            i += 1
            continue
        hit = None
        for L in range(min(max_len, n - i), V5["MIN_TITLE_LEN"] - 1, -1):
            if bounds is not None and i + L not in bounds:
                continue
            s = text[i:i + L]
            if s in surface:
                hit = s
                break
        if hit:
            out.append((hit, surface[hit]))
            i += len(hit)
        else:
            i += 1
    return out


TITLE_INDEX = build_title_index()
CHUNKS_OF = TITLE_INDEX["chunks_of"]
SURFACE = build_surface_map(CHUNKS_OF.keys())
print("[v5] 記事 %d / 照合表記 %d" % (len(CHUNKS_OF), len(SURFACE)))


# ---------------------------------------------------------------------
# タイトル特異度（DF / IDF）の計算
# ---------------------------------------------------------------------
_TITLE_DF_CACHE = {}


def title_specificity(title):
    # タイトル構成語の最小 BM25 文書頻度 (DF) と IDF を算出
    res = _TITLE_DF_CACHE.get(title)
    if res is not None:
        return res
    base = _PAREN.sub("", norm(title))
    min_df = None
    if bm25 is not None:
        for tok in sudachi_tokenize(base):
            j = bm25.vocab.get(tok)
            if j is not None:
                df = int(bm25.indptr[j + 1] - bm25.indptr[j])
                if min_df is None or df < min_df:
                    min_df = df
    if min_df is None:
        min_df = len(CHUNKS_OF.get(title, [])) * 20
    n_chunks = len(CHUNKS_OF.get(title, []))
    idf = 1.0 / (np.log2(2.0 + max(min_df, 1)) * (1.0 + 0.15 * np.log2(1.0 + n_chunks)))
    res = (min_df, float(idf))
    _TITLE_DF_CACHE[title] = res
    return res


# ---------------------------------------------------------------------
# スコア計算
# ---------------------------------------------------------------------
def bm25_subset_scores(query, candidate_ids):
    ids = np.asarray(sorted(set(candidate_ids)), dtype=np.int64)
    if not len(ids):
        return {}
    scores = np.zeros(len(ids), dtype=np.float32)
    for j in {bm25.vocab[t] for t in sudachi_tokenize(query) if t in bm25.vocab}:
        s, e = bm25.indptr[j], bm25.indptr[j + 1]
        posting = bm25.indices[s:e]
        pos = np.searchsorted(ids, posting)
        ok = np.flatnonzero(pos < len(ids))
        ok = ok[ids[pos[ok]] == posting[ok]]
        if len(ok):
            np.add.at(scores, pos[ok], bm25.weights[s:e][ok])
    return {int(c): float(v) for c, v in zip(ids, scores)}


if "RERANK_MEMO" not in globals():
    RERANK_MEMO = {}


class ScoreCache:
    def __init__(self, query):
        self.query, self.score, self.chunk = query, RERANK_MEMO.setdefault(query, {}), {}

    def ensure(self, cids):
        cids = list(dict.fromkeys(cids))
        need_text = [c for c in cids if c not in self.chunk]
        if need_text:
            for c in get_chunks(need_text):
                self.chunk[c["chunk_id"]] = c
        todo = [c for c in cids if c not in self.score]
        if todo:
            vals = reranker.score(self.query, [self.chunk[c]["title"] + "\n" + self.chunk[c]["text"] for c in todo])
            for c, v in zip(todo, vals):
                self.score[c] = float(v)


def is_long(title):
    return len(CHUNKS_OF.get(title, [])) > V5["FULL_ARTICLE_MAX"]


def article_candidates(title, lex):
    cids = CHUNKS_OF.get(title, [])
    if not is_long(title) or lex is None:
        return cids[:max(V5["FULL_ARTICLE_MAX"], 1)]
    head_cids = cids[:V5["HEAD_CHUNKS"]]
    top = sorted(cids, key=lambda c: (-lex.get(c, 0.0), c))[:V5["IN_ARTICLE_BM25"]]
    return list(dict.fromkeys(head_cids + top))


def pick_from_articles(titles, cache, lex, max_articles, per_article, exclude, min_score, group=None):
    ranked_articles = []
    if max_articles <= 0 or per_article <= 0:
        return [], []
    for t in titles:
        cands = article_candidates(t, lex)
        cache.ensure(cands)
        best = sorted(cands, key=lambda c: (-cache.score[c], c))
        if best and cache.score[best[0]] >= min_score:
            ranked_articles.append((cache.score[best[0]], t, best))
    ranked_articles.sort(key=lambda x: -x[0])
    picked, used, n_art = [], set(), 0
    for _, t, best in ranked_articles:
        if n_art >= max_articles:
            break
        key = group.get(t, t) if group else t
        if key in used:
            continue
        used.add(key)
        n_art += 1
        picked += [c for c in best if c not in exclude][:per_article]
    return picked, [(t, s) for s, t, _ in ranked_articles]


def ensure_dense(queries):
    for name in DENSE_NAMES:
        todo = [q for q in dict.fromkeys(queries) if q not in DENSE_RESULTS[name]]
        if todo:
            t0 = time.time()
            DENSE_RESULTS[name].update(search_dense_index(name, todo))
            print("[v5] dense %s: %d 問（%.0f s）" % (name, len(todo), time.time() - t0))


# ---------------------------------------------------------------------
# v5 の retrieve
# ---------------------------------------------------------------------
def retrieve_v5(query):
    cache = ScoreCache(query)
    # 段1（基準: BM25+Ruri → RRF → Ruri リランク）
    fused = fuse({name: SEARCHERS[name](query) for name in RETRIEVERS})
    stage1_pool = fused[:RERANK_CANDIDATES]
    cache.ensure(stage1_pool)
    stage1 = sorted(stage1_pool, key=lambda c: (-cache.score[c], c))
    stage1_titles = {cache.chunk[cid]["title"] for cid in stage1[:50]}

    def floor(rank):
        return cache.score[stage1[min(rank, len(stage1)) - 1]] if stage1 else -float("inf")

    head = stage1[:V5["K1"]]

    # 段2Q: 質問文から抽出した記事の候補取得
    q_titles, q_group, seen_surfaces = [], {}, set()
    matched_q = match_titles(query, SURFACE)
    def _surface_priority(item):
        surf, ts = item
        min_df = min(title_specificity(t)[0] for t in ts)
        is_generic = 1 if min_df >= V5["B_MAX_TITLE_DF"] else 0
        return (is_generic, -len(surf), min_df)
    for surface, titles in sorted(matched_q, key=_surface_priority):
        if surface in seen_surfaces:
            continue
        seen_surfaces.add(surface)
        if len(seen_surfaces) > V5["Q_CANDIDATE_SURFACES"]:
            break
        ordered_t = sorted(titles, key=lambda t: (
            1 if title_specificity(t)[0] >= V5["B_MAX_TITLE_DF"] else 0,
            0 if t in stage1_titles else 1, len(t), t
        ))
        for t in ordered_t[:V5["Q_MAX_PER_SURFACE"]]:
            if t not in q_titles:
                q_titles.append(t)
                q_group[t] = surface

    lex_q = None
    if bm25 is not None and q_titles:
        lex_q = bm25_subset_scores(query, [c for t in q_titles if is_long(t) for c in CHUNKS_OF[t]])

    q_pick, q_rank = pick_from_articles(q_titles, cache, lex_q, V5["Q_MAX_ARTICLES"], V5["Q_PER_ARTICLE"],
                                        set(head), floor(V5["Q_MIN_STAGE1_RANK"]), q_group)
    q_picked_titles = {cache.chunk[cid]["title"] for cid in q_pick}

    # 段2B: 上位本文から抽出した中継記事の候補取得
    weight = defaultdict(float)
    b_sources = list(dict.fromkeys(stage1[:V5["B_SOURCE_PASSAGES"]] + q_pick[:V5["B_Q_SOURCE_PASSAGES"]]))
    cache.ensure(b_sources)
    exclude_b_titles = set(q_titles) | q_picked_titles
    max_df = V5["B_MAX_TITLE_DF"]
    for rank, cid in enumerate(b_sources):
        c = cache.chunk[cid]
        for surface, titles in match_titles(c["text"], SURFACE):
            ordered_t = sorted(titles, key=lambda t: (0 if t in stage1_titles else 1, len(t), t))
            for t in ordered_t[:2]:
                if t == c["title"] or t in exclude_b_titles:
                    continue
                df, idf = title_specificity(t)
                if df >= max_df:
                    continue
                weight[t] += idf / (rank + 1)
    b_titles = sorted(weight, key=lambda t: (-weight[t], -len(t), t))[:V5["B_CANDIDATE_ARTICLES"]]

    lex_b = None
    if bm25 is not None and b_titles:
        lex_b = bm25_subset_scores(query, [c for t in b_titles if is_long(t) for c in CHUNKS_OF[t]])

    b_pick, b_rank = pick_from_articles(b_titles, cache, lex_b, V5["B_MAX_ARTICLES"], V5["B_PER_ARTICLE"],
                                        set(head) | set(q_pick), floor(V5["B_MIN_STAGE1_RANK"]))

    # 統合: 段1・段2B・段2Q の候補を枠内へ配分
    order = list(dict.fromkeys(head + b_pick + q_pick + stage1[V5["K1"]:]))[:V5["TOTAL_MAX"]]
    if V5["ORDER"] == "score":
        order.sort(key=lambda c: (-cache.score[c], c))
    cache.ensure(order)
    contexts, chars = [], 0
    for cid in order:
        c = cache.chunk[cid]
        if contexts and chars + len(c["text"]) > V5["MAX_CONTEXT_CHARS"]:
            break
        contexts.append({"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]})
        chars += len(c["text"])

    src = {c: "s1" for c in head}
    src.update({c: "q" for c in q_pick if c not in src})
    src.update({c: "b" for c in b_pick if c not in src})
    V5_DEBUG[query] = {"q_matched": q_titles, "b_matched": b_titles, "q_titles": q_rank, "b_titles": b_rank,
                       "sources": [src.get(c["chunk_id"], "s1fill") for c in contexts],
                       "scores": [cache.score[c["chunk_id"]] for c in contexts]}
    return contexts


retrieve = retrieve_v5
retrieve_v4 = retrieve_v5
print("[v5] retrieve を v5 に差し替えた:", {k: V5[k] for k in ("K1", "Q_MAX_ARTICLES", "Q_PER_ARTICLE",
                                                         "B_MAX_ARTICLES", "B_PER_ARTICLE", "TOTAL_MAX", "ORDER")})
