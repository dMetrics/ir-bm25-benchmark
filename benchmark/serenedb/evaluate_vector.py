from typing import List

import typer
from wasabi import msg

from benchmark.serenedb.common import VECTOR_DIMS, get_query_vector, index_of, run_all


def vector_sql(index_name: str, limit: int) -> str:
    """ANN cosine kNN through the HNSW index. Params: query vector."""
    return f"""
        SELECT _id, 1 - dist AS score FROM (
            SELECT _id, vector <=> %s::FLOAT[{VECTOR_DIMS}] AS dist
            FROM {index_name}
            ORDER BY dist
            LIMIT {limit}
        ) knn
        ORDER BY score DESC, _id
    """


def evaluate(
        data_paths: str = "data/trec-covid",
        splits: str = "test",
        table_names: str = "trec_covid_hybrid",
        k_values: List[int] = [1, 2, 5, 10],
        limit_k: int = 2000,
        ef_search: int = -1,  # sdb_hnsw_ef_search; -1 = server default
        query_prompt: bool = False,  # False = encode queries like the ClickHouse scripts (stella DOCUMENT)
        database: str = "postgres",
        host: str = "localhost",
        port: int = 7890,
        username: str = "postgres",
        password: str = ""
):
    """
    Evaluate SereneDB vector (kNN, cosine) search on one or more hybrid tables (comma-separated).
    """
    msg.info(f"Vector search (limit={limit_k}, ef_search={ef_search}, query_prompt={query_prompt})")

    def make_builder(conn, table_name):
        sql = vector_sql(index_of(table_name), limit_k)
        return lambda query_id, query_text: (sql, (get_query_vector(query_text, query_prompt),))

    settings = {"sdb_hnsw_ef_search": ef_search} if ef_search > 0 else None
    run_all("vector", make_builder, data_paths, splits, table_names, k_values, database, host, port, username,
            password, session_settings=settings)


if __name__ == "__main__":
    typer.run(evaluate)
