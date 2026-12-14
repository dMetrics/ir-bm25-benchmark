from typing import List

import typer
from wasabi import msg

from benchmark.serenedb.common import clean_query, index_of, run_all, text_match


def bm25_sql(index_name: str, title_boost: float, k1: float, b: float, limit: int) -> str:
    """BM25 over title OR content (multi-token text is OR-ed, field scores summed). Params: title text, content text."""
    return f"""
        SELECT _id, BM25({index_name}.tableoid, {k1}, {b}) AS score
        FROM {index_name}
        WHERE {text_match(title_boost)}
        ORDER BY score DESC, _id
        LIMIT {limit}
    """


def evaluate(
        data_paths: str = "data/trec-covid",
        splits: str = "test",
        table_names: str = "trec_covid",
        k_values: List[int] = [1, 2, 5, 10],
        title_boost: float = 1.5,  # same title weight as the ClickHouse BM25 SQL
        k1: float = 1.2,
        b: float = 0.75,
        limit_k: int = 2000,
        database: str = "postgres",
        host: str = "localhost",
        port: int = 7890,
        username: str = "postgres",
        password: str = ""
):
    """
    Evaluate SereneDB native BM25 on one or more tables/datasets (comma-separated, results shown side by side).

    Example:
        --data-paths "data/trec-covid,data/nfcorpus" --splits "test" --table-names "trec_covid,nfcorpus"

    Tuned on nfcorpus (see RESULTS-SERENEDB.md), same table, title and content still searched separately:
        --title-boost 0.5 --k1 2.0 --b 0.75
    """
    msg.info(f"BM25 (k1={k1}, b={b}, title_boost={title_boost}, limit={limit_k})")

    def make_builder(conn, table_name):
        sql = bm25_sql(index_of(table_name), title_boost, k1, b, limit_k)

        def build(query_id, query_text):
            q = clean_query(query_text)
            return (sql, (q, q)) if q else None
        return build

    run_all("bm25", make_builder, data_paths, splits, table_names, k_values, database, host, port, username, password)


if __name__ == "__main__":
    typer.run(evaluate)
