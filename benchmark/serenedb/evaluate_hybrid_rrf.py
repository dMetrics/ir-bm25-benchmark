from typing import List

import typer
from wasabi import msg

from benchmark.serenedb.common import (
    VECTOR_DIMS, clean_query, get_query_vector, index_of, run_all, text_match,
)
from benchmark.serenedb.evaluate_vector import vector_sql


def rrf_sql(index_name: str, title_boost: float, k1: float, b: float, fts_weight: float, vec_weight: float,
            rrf_k: int, window: int) -> str:
    """
    Reciprocal Rank Fusion as in https://serenedb.com/docs/search/hybrid-search :
    RANK() per branch, UNION ALL, GROUP BY id, ORDER BY SUM(1.0 / (k + rank)) DESC, id.
    fts_weight / vec_weight default to 1 (the docs' unweighted form).
    Params: title text, content text, query vector.
    """
    return f"""
        WITH fused AS (
            SELECT _id, CAST({float(fts_weight)} AS DOUBLE PRECISION) AS w, RANK() OVER (ORDER BY s DESC) AS rank FROM (
                SELECT _id, BM25({index_name}.tableoid, {k1}, {b}) AS s FROM {index_name}
                WHERE {text_match(title_boost)}
                ORDER BY s DESC LIMIT {window}
            ) lex
            UNION ALL
            SELECT _id, CAST({float(vec_weight)} AS DOUBLE PRECISION) AS w, RANK() OVER (ORDER BY dist) AS rank FROM (
                SELECT _id, vector <=> %s::FLOAT[{VECTOR_DIMS}] AS dist FROM {index_name}
                ORDER BY dist LIMIT {window}
            ) vec
        )
        SELECT _id, SUM(w / ({rrf_k} + rank)) AS rrf_score
        FROM fused
        GROUP BY _id
        ORDER BY rrf_score DESC, _id
        LIMIT {2 * window}
    """


def evaluate(
        data_paths: str = "data/trec-covid",
        splits: str = "test",
        table_names: str = "trec_covid_hybrid",
        k_values: List[int] = [1, 2, 5, 10],
        rrf_k: int = 60,
        window: int = 100,  # candidates per branch (docs: 50-100 navigational, 200+ exploratory)
        fts_weight: float = 1.0,
        vec_weight: float = 1.0,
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
    Evaluate SereneDB hybrid search with RRF on one or more hybrid tables (comma-separated).
    Defaults follow https://serenedb.com/docs/search/hybrid-search (k=60, equal weights, 100 per branch);
    `--rrf-k 30 --fts-weight 3 --window 2000` reproduces the ClickHouse RRF scripts.
    """
    msg.info(f"Hybrid RRF search (k={rrf_k}, window={window}, fts_weight={fts_weight}, vec_weight={vec_weight})")

    def make_builder(conn, table_name):
        index_name = index_of(table_name)
        sql = rrf_sql(index_name, title_boost, k1, b, fts_weight, vec_weight, rrf_k, window)
        knn_only = vector_sql(index_name, 2 * window)

        def build(query_id, query_text):
            q = clean_query(query_text)
            vec = get_query_vector(query_text, query_prompt)
            if not q:
                return knn_only, (vec,)
            return sql, (q, q, vec)
        return build

    settings = {"sdb_hnsw_ef_search": ef_search} if ef_search > 0 else None
    run_all("hybrid_rrf", make_builder, data_paths, splits, table_names, k_values, database, host, port, username,
            password, session_settings=settings)


if __name__ == "__main__":
    typer.run(evaluate)
