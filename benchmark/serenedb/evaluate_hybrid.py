from enum import Enum
from typing import List

import typer
from wasabi import msg

from benchmark.serenedb.common import (
    VECTOR_DIMS, clean_query, get_query_vector, index_of, run_all, text_match,
)
from benchmark.serenedb.evaluate_vector import vector_sql


class Norm(str, Enum):
    minmax = "minmax"  # SereneDB docs: per-branch min-max (https://serenedb.com/docs/search/recipes/ranking/reciprocal-rank-fusion)
    max = "max"        # ClickHouse hybrid scripts: BM25 / max(BM25) and raw cosine similarity


def hybrid_sql(index_name: str, title_boost: float, k1: float, b: float, alpha: float, window: int,
               norm: Norm) -> str:
    """
    Weighted fusion: (1 - alpha) * norm(BM25) + alpha * norm(vector), summed per _id over the union of the
    top-`window` BM25 hits and top-`window` kNN hits (UNION ALL + GROUP BY, as in the SereneDB docs).
    Params: title text, content text, query vector.
    """
    if norm == Norm.minmax:
        # Docs recipe: min-max per branch; a branch whose scores are all equal maps to 1.0.
        # Branch 2 is a distance (lower is better), so it is inverted.
        normed = """
            SELECT _id, branch,
                   CASE WHEN max(s) OVER w = min(s) OVER w THEN 1.0
                        WHEN branch = 1 THEN (s - min(s) OVER w) / (max(s) OVER w - min(s) OVER w)
                        ELSE (max(s) OVER w - s) / (max(s) OVER w - min(s) OVER w)
                   END AS ns
            FROM hits
            WINDOW w AS (PARTITION BY branch)
        """
    else:
        normed = """
            SELECT _id, branch,
                   CASE WHEN branch = 1 THEN s / nullif(max(s) OVER w, 0) ELSE greatest(1 - s, 0) END AS ns
            FROM hits
            WINDOW w AS (PARTITION BY branch)
        """
    return f"""
        WITH hits AS (
            SELECT 1 AS branch, _id, s FROM (
                SELECT _id, BM25({index_name}.tableoid, {k1}, {b}) AS s FROM {index_name}
                WHERE {text_match(title_boost)}
                ORDER BY s DESC LIMIT {window}
            ) lex
            UNION ALL
            SELECT 2 AS branch, _id, s FROM (
                SELECT _id, vector <=> %s::FLOAT[{VECTOR_DIMS}] AS s FROM {index_name}
                ORDER BY s LIMIT {window}
            ) vec
        ),
        normed AS ({normed})
        SELECT _id, SUM(CASE WHEN branch = 1 THEN {1.0 - alpha} ELSE {alpha} END * ns) AS hybrid_score
        FROM normed
        GROUP BY _id
        ORDER BY hybrid_score DESC, _id
        LIMIT {2 * window}
    """


def evaluate(
        data_paths: str = "data/trec-covid",
        splits: str = "test",
        table_names: str = "trec_covid_hybrid",
        k_values: List[int] = [1, 2, 5, 10],
        alpha: float = 0.5,  # 0.0 = pure BM25, 1.0 = pure vector
        norm: Norm = Norm.minmax,
        window: int = 100,  # candidates per branch (docs: 50-100 navigational, 200+ exploratory)
        title_boost: float = 1.5,
        k1: float = 1.2,
        b: float = 0.75,
        ef_search: int = -1,
        query_prompt: bool = False,
        database: str = "postgres",
        host: str = "localhost",
        port: int = 7890,
        username: str = "postgres",
        password: str = ""
):
    """
    Evaluate SereneDB hybrid (weighted BM25 + vector) search on one or more hybrid tables (comma-separated).
    Defaults follow https://serenedb.com/docs/search/hybrid-search; `--norm max --window 2000` reproduces
    the ClickHouse hybrid scripts.
    """
    msg.info(f"Hybrid weighted search (alpha={alpha}, norm={norm.value}, window={window}, title_boost={title_boost})")

    def make_builder(conn, table_name):
        index_name = index_of(table_name)
        sql = hybrid_sql(index_name, title_boost, k1, b, alpha, window, norm)
        knn_only = vector_sql(index_name, 2 * window)

        def build(query_id, query_text):
            q = clean_query(query_text)
            vec = get_query_vector(query_text, query_prompt)
            if not q:  # nothing to match lexically
                return knn_only, (vec,)
            return sql, (q, q, vec)
        return build

    settings = {"sdb_hnsw_ef_search": ef_search} if ef_search > 0 else None
    run_all(f"hybrid_{norm.value}", make_builder, data_paths, splits, table_names, k_values, database, host, port,
            username, password, session_settings=settings)


if __name__ == "__main__":
    typer.run(evaluate)
