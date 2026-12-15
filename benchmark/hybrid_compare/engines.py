"""
One adapter per engine. Every method takes the query text and a precomputed query vector and returns
[(doc_id, score)] best first, where a higher score is better (vector distances are turned into 1 - distance).

Text branch = each engine's BM25 setup from the BM25 comparison (RESULTS-SERENEDB.md):
    SereneDB    tuned: title ^0.5 OR content, BM25 k1 2.0 b 0.75, ES stop words + English stemmer
    Manticore   es_like: MATCH('@(title,content)"q"/1'), bm25f(1.2, 0.75, title=1, content=1)
    ClickHouse  benachmarking-ch SQL BM25 on NLTK tokens, title x1.5, x(1 + 0.1 * matched terms)

Modes:
    vector     ANN top-k (each engine's HNSW index, default search parameters unless ef is given)
    rrf        same formula on every engine: sum of 1 / (rank_constant + rank) over the text top-`window` and the
               vector top-`window`, weights --fts-weight / --vec-weight (default 1:1). Manticore uses its native OPTION fusion_method='rrf'.
    weighted   SereneDB: docs min-max fusion; ClickHouse: its script's BM25 / max(BM25) + cosine similarity.
               (Manticore has no score-based fusion.)
"""
import re
import time
from typing import List, Optional, Tuple

import numpy as np

Hits = List[Tuple[str, float]]


def vec_literal(vec: np.ndarray, open_="[", close="]") -> str:
    return open_ + ",".join(repr(float(x)) for x in vec) + close


class SereneDB:
    name = "serenedb"

    def __init__(self, table: str, host="localhost", port=7890, username="postgres", password="",
                 database="postgres", title_boost=0.5, k1=2.0, b=0.75, ef: Optional[int] = None):
        from benchmark.serenedb.prepare import connect
        from benchmark.serenedb.common import index_of
        self.conn = connect(host, port, username, password, database)
        if ef:
            self.conn.execute(f"SET sdb_hnsw_ef_search = {int(ef)}")
        self.index = index_of(table)
        self.title_boost, self.k1, self.b = title_boost, k1, b

    def _run(self, sql: str, params: tuple) -> Tuple[list, float]:
        t0 = time.perf_counter()
        rows = self.conn.execute(sql, params).fetchall()
        return rows, time.perf_counter() - t0

    def vector(self, text, vec, k=100):
        from benchmark.serenedb.evaluate_vector import vector_sql
        rows, t = self._run(vector_sql(self.index, k), (vec.tolist(),))  # vector_sql already returns 1 - distance
        return [(d, float(s)) for d, s in rows], t

    def rrf(self, text, vec, window=100, rank_constant=60, k=100, fts_weight=1.0, vec_weight=1.0):
        from benchmark.serenedb.common import clean_query
        from benchmark.serenedb.evaluate_hybrid_rrf import rrf_sql
        q = clean_query(text)
        if not q:
            return self.vector(text, vec, k)
        sql = rrf_sql(self.index, self.title_boost, self.k1, self.b, fts_weight, vec_weight, rank_constant, window)
        rows, t = self._run(sql, (q, q, vec.tolist()))
        return [(d, float(s)) for d, s in rows][:k], t

    def weighted(self, text, vec, alpha=0.5, window=100, k=100):
        from benchmark.serenedb.common import clean_query
        from benchmark.serenedb.evaluate_hybrid import Norm, hybrid_sql
        q = clean_query(text)
        if not q:
            return self.vector(text, vec, k)
        sql = hybrid_sql(self.index, self.title_boost, self.k1, self.b, alpha, window, Norm.minmax)
        rows, t = self._run(sql, (q, q, vec.tolist()))
        return [(d, float(s)) for d, s in rows][:k], t


class Manticore:
    name = "manticore"
    RANKER = ("ranker=expr('10000 * bm25f(1.2,0.75,{title=1,content=1})'), idf='plain,tfidf_unnormalized'")

    def __init__(self, table: str, host="http://127.0.0.1:9308", ef: Optional[int] = None):
        import manticoresearch
        self.client = manticoresearch.ApiClient(manticoresearch.Configuration(host=host))
        self.api = manticoresearch.UtilsApi(self.client)
        self.table = table
        self.knn_opts = f", {{ef={int(ef)}}}" if ef else ""

    @staticmethod
    def match(text: str) -> str:
        # Same query string as benchmark/manticore/evaluate.py (quorum 1 = OR of the words).
        q = '"{}"/1'.format(text.replace("'", ""))
        q = re.sub(r'[^\x00-\x7F\x80-\xFFĀ-ſƀ-ɏḀ-ỿ]', '', q)
        return f"MATCH('@(title,content){q}')"

    def _run(self, sql: str) -> Tuple[list, float]:
        t0 = time.perf_counter()
        resp = self.api.sql(sql, raw_response=True)
        elapsed = time.perf_counter() - t0
        if isinstance(resp, list):
            resp = resp[0]
        if resp.get("error"):
            raise RuntimeError(resp["error"])
        return resp.get("data", []), elapsed

    def vector(self, text, vec, k=100):
        sql = (f"SELECT _id, knn_dist() AS d FROM {self.table} "
               f"WHERE knn(vector, {vec_literal(vec, '(', ')')}{self.knn_opts}) LIMIT {k}")
        rows, t = self._run(sql)
        return [(r["_id"], 1.0 - float(r["d"])) for r in rows], t

    def rrf(self, text, vec, window=100, rank_constant=60, k=100, fts_weight=1.0, vec_weight=1.0):
        if not text.strip():
            return self.vector(text, vec, k)
        sql = (f"SELECT _id, hybrid_score() AS s FROM {self.table} "
               f"WHERE {self.match(text)} AS text AND knn(vector, {vec_literal(vec, '(', ')')}{self.knn_opts}) AS dense "
               f"LIMIT {k} OPTION fusion_method='rrf', rank_constant={rank_constant}, window_size={window}, "
               f"fusion_weights=(text={float(fts_weight)}, dense={float(vec_weight)}), {self.RANKER}")
        rows, t = self._run(sql)
        return [(r["_id"], float(r["s"])) for r in rows], t

    def weighted(self, *args, **kwargs):
        raise NotImplementedError("Manticore only has RRF fusion")


class ClickHouse:
    name = "clickhouse"

    def __init__(self, table: str, host="localhost", port=8123, username="default", password="default",
                 database="lis", ef: Optional[int] = None):
        import clickhouse_connect
        self.client = clickhouse_connect.get_client(host=host, port=port, username=username, password=password,
                                                    database=database, connect_timeout=600, compress=True)
        self.client.command("SET max_execution_time = 60")
        self.settings = {"hnsw_candidate_list_size_for_search": int(ef)} if ef else {}
        self.table, self.database = table, database
        self.stats_table = f"term_stats_{table}"
        row = self.client.query(f"SELECT count(), avg(title_len), avg(content_len) FROM {table}").result_rows[0]
        self.N, self.avg_title, self.avg_content = float(row[0]), float(row[1] or 1), float(row[2] or 1)

    @staticmethod
    def tokens(text: str) -> List[str]:
        # Same as benachmarking-ch clickhouse/evaluate_hybrid.py process_query.
        import nltk
        from benchmark.clickhouse.prepare import lemmatizer, stemmer, stop_words
        text = re.sub(r'[^a-zA-Z0-9\s]', '', text or "")
        return [stemmer.stem(lemmatizer.lemmatize(w)) for w in nltk.word_tokenize(text.lower())
                if w.isalnum() and w not in stop_words]

    def _fts_cte(self, q_tokens: List[str], limit: int) -> str:
        """The benachmarking-ch evaluate_hybrid.py FTS candidates, verbatim apart from the parameters."""
        toks = "[" + ",".join(f"'{t}'" for t in q_tokens) + "]"
        return f"""
            {toks} AS query_tokens, 1.2 AS k1, 0.75 AS b,
            {self.N} AS N, {self.avg_title} AS avg_title, {self.avg_content} AS avg_content,
            fts AS (
                SELECT _id,
                    sum(
                        (if(tf_title > 0,
                            (log(1 + (N - stats.df_title + 0.5) / (stats.df_title + 0.5))) * (((k1 + 1) * tf_title) / (k1 * (1 - b + b * (title_len / avg_title)) + tf_title)),
                            0) * 1.5)
                      + (if(tf_content > 0,
                            (log(1 + (N - stats.df_content + 0.5) / (stats.df_content + 0.5))) * (((k1 + 1) * tf_content) / (k1 * (1 - b + b * (content_len / avg_content)) + tf_content)),
                            0) * 1.0)
                    ) AS base_score,
                    uniq(matched_term) AS match_count,
                    (base_score * (1 + (0.1 * match_count))) AS fts_score
                FROM {self.table}
                ARRAY JOIN arrayIntersect(arrayConcat(title_tokens, content_tokens), query_tokens) AS matched_term
                INNER JOIN {self.database}.{self.stats_table} AS stats ON stats.term = matched_term
                WHERE (countEqual(title_tokens, matched_term) AS tf_title) >= 0
                  AND (countEqual(content_tokens, matched_term) AS tf_content) >= 0
                  AND (tf_title > 0 OR tf_content > 0)
                GROUP BY _id, title_len, content_len
                ORDER BY fts_score DESC
                LIMIT {limit}
            )"""

    def _run(self, sql: str) -> Tuple[list, float]:
        t0 = time.perf_counter()
        rows = self.client.query(sql, settings=self.settings).result_rows
        return rows, time.perf_counter() - t0

    def vector(self, text, vec, k=100):
        # ORDER BY distance ASC LIMIT k is the shape the vector_similarity index serves.
        sql = (f"SELECT _id, cosineDistance(vector, {vec_literal(vec)}) AS d FROM {self.table} "
               f"ORDER BY d ASC LIMIT {k}")
        rows, t = self._run(sql)
        return [(d, 1.0 - float(s)) for d, s in rows], t

    def rrf(self, text, vec, window=100, rank_constant=60, k=100, fts_weight=1.0, vec_weight=1.0):
        q_tokens = self.tokens(text)
        if not q_tokens:
            return self.vector(text, vec, k)
        sql = f"""
            WITH {self._fts_cte(q_tokens, window)},
            vec AS (
                SELECT _id, cosineDistance(vector, {vec_literal(vec)}) AS d FROM {self.table}
                ORDER BY d ASC LIMIT {window}
            ),
            fused AS (
                SELECT _id, {float(fts_weight)} / ({rank_constant} + rank() OVER (ORDER BY fts_score DESC)) AS s FROM fts
                UNION ALL
                SELECT _id, {float(vec_weight)} / ({rank_constant} + rank() OVER (ORDER BY d ASC)) AS s FROM vec
            )
            SELECT _id, sum(s) AS rrf_score FROM fused GROUP BY _id ORDER BY rrf_score DESC, _id LIMIT {k}
        """
        rows, t = self._run(sql)
        return [(d, float(s)) for d, s in rows], t

    def weighted(self, text, vec, alpha=0.5, window=2000, k=100):
        """benachmarking-ch evaluate_hybrid.py: (1-alpha) * BM25/max(BM25) + alpha * max(cosine sim, 0)."""
        q_tokens = self.tokens(text)
        if not q_tokens:
            return self.vector(text, vec, k)
        sql = f"""
            WITH {vec_literal(vec)} AS query_vector, {1.0 - alpha} AS w_fts, {alpha} AS w_vec,
            {self._fts_cte(q_tokens, window)},
            fts_stats AS (SELECT cast(ifNull(max(fts_score), 0.0) AS Float64) AS fts_max FROM fts),
            vec AS (
                SELECT _id, (1 - cosineDistance(vector, query_vector)) AS vec_score FROM {self.table}
                ORDER BY (1 - cosineDistance(vector, query_vector)) DESC LIMIT {window}
            ),
            cand AS (SELECT _id FROM fts UNION DISTINCT SELECT _id FROM vec),
            scored AS (
                SELECT c._id AS _id, ifNull(f.fts_score, 0.0) AS raw_fts, ifNull(v.vec_score, 0.0) AS raw_vec,
                       if(fs.fts_max > 0, raw_fts / fs.fts_max, 0.0) AS fts_norm,
                       if(raw_vec < 0, 0.0, raw_vec) AS vec_norm,
                       (w_fts * fts_norm) + (w_vec * vec_norm) AS hybrid_score
                FROM cand c LEFT JOIN fts f USING (_id) LEFT JOIN vec v USING (_id) CROSS JOIN fts_stats fs
            )
            SELECT _id, hybrid_score FROM scored ORDER BY hybrid_score DESC, _id LIMIT {k}
        """
        rows, t = self._run(sql)
        return [(d, float(s)) for d, s in rows], t


ENGINES = {"serenedb": SereneDB, "manticore": Manticore, "clickhouse": ClickHouse}
