"""
ClickHouse hybrid table loaded from saved embeddings (no re-embedding).

Same schema and NLTK token processing as the benachmarking-ch `prepare_hybrid.py` (tokens + lengths for the SQL BM25,
`vector Array(Float32)` with an HNSW cosineDistance index), plus the `term_stats_<table>` document-frequency table
that `evaluate_hybrid.py --term-stats-index` needs. Row i of the .npy file is line i of the corpus.

    python -m benchmark.clickhouse.prepare_hybrid_npy data/trec-covid/corpus.jsonl --table-name trec_covid_hybrid \
        --embeddings-file data/trec-covid/stella_400m_embeddings.npy --recreate
"""
import json
import sys
import time

import clickhouse_connect
import numpy as np
import typer
from wasabi import msg

from benchmark.clickhouse.prepare import process_text

VECTOR_DIMS = 1024


def prepare(
        data_file: str,
        embeddings_file: str = typer.Option(..., help="stella-400m .npy from benchmark.serenedb.embed"),
        table_name: str = "trec_covid_hybrid",
        database: str = "lis",
        recreate: bool = False,
        optimize: bool = True,  # OPTIMIZE FINAL: one part, one vector index (like Manticore's OPTIMIZE)
        insert_batch_size: int = 1000,
        host: str = "localhost",
        port: int = 8123,
        username: str = "default",
        password: str = "default",
):
    vectors = np.load(embeddings_file, mmap_mode="r")
    with open(data_file) as f:
        n_docs = sum(1 for _ in f)
    if vectors.shape != (n_docs, VECTOR_DIMS):
        msg.fail(f"{embeddings_file} has shape {vectors.shape}, expected ({n_docs}, {VECTOR_DIMS})")
        sys.exit(1)

    client = clickhouse_connect.get_client(host=host, port=port, username=username, password=password,
                                           database=database, connect_timeout=600, compress=True)
    stats_table = f"term_stats_{table_name}"
    if recreate:
        client.command(f"DROP TABLE IF EXISTS {database}.{stats_table}")
        client.command(f"DROP TABLE IF EXISTS {database}.{table_name}")

    client.command(f"""
        CREATE TABLE {database}.{table_name}
        (
            _id String,
            title String,
            content String CODEC(ZSTD(3)),
            url String,
            title_clean String MATERIALIZED lower(replaceRegexpAll(title, '[^a-zA-Z0-9\\s]', '')),
            content_clean String MATERIALIZED lower(replaceRegexpAll(title, '[^a-zA-Z0-9\\s]', '')),
            title_tokens Array(String),
            content_tokens Array(String),
            title_len UInt32,
            content_len UInt32,
            vector Array(Float32) CODEC(NONE),
            INDEX idx_title (title_clean) TYPE text(tokenizer = splitByNonAlpha),
            INDEX idx_content (content_clean) TYPE text(tokenizer = splitByNonAlpha),
            INDEX chunk_vec_idx vector TYPE vector_similarity('hnsw', 'cosineDistance', {VECTOR_DIMS}) GRANULARITY 100000000,
            CONSTRAINT check_vector_len CHECK length(vector) = {VECTOR_DIMS}
        )
        ENGINE = MergeTree() ORDER BY _id SETTINGS index_granularity = 8192
    """)

    columns = ['_id', 'title', 'content', 'url', 'title_tokens', 'content_tokens', 'title_len', 'content_len',
               'vector']
    start_time = time.time()
    rows = []
    inserted = 0
    with open(data_file) as f:
        for i, line in enumerate(f):
            doc = json.loads(line)
            title, content = doc.get("title", ""), doc.get("text", "")
            t_tokens, t_len = process_text(title)
            c_tokens, c_len = process_text(content)
            rows.append((doc.get("_id", ""), title, content, doc.get("metadata", {}).get("url", ""),
                         t_tokens, c_tokens, t_len, c_len, np.asarray(vectors[i], dtype=np.float32).tolist()))
            if len(rows) >= insert_batch_size:
                client.insert(table_name, rows, column_names=columns)
                inserted += len(rows)
                print(f"Inserted batch: {len(rows)} rows. Total: {inserted}")
                rows = []
    if rows:
        client.insert(table_name, rows, column_names=columns)
        inserted += len(rows)
    insert_s = time.time() - start_time

    if optimize:
        t0 = time.time()
        client.command(f"OPTIMIZE TABLE {database}.{table_name} FINAL", settings={"alter_sync": 2})
        msg.info(f"OPTIMIZE FINAL in {time.time() - t0:.1f}s")

    t0 = time.time()
    client.command(f"CREATE TABLE {database}.{stats_table} (term String, df_title UInt64, df_content UInt64) "
                   f"ENGINE = MergeTree ORDER BY term")
    client.command(f"""
        INSERT INTO {database}.{stats_table}
        SELECT term, countIf(has(title_tokens, term)), countIf(has(content_tokens, term))
        FROM {database}.{table_name}
        ARRAY JOIN arrayDistinct(arrayConcat(title_tokens, content_tokens)) AS term
        GROUP BY term
    """)
    msg.info(f"{stats_table} built in {time.time() - t0:.1f}s")
    msg.good(f"Inserted {inserted} documents in {insert_s:.1f}s, total {time.time() - start_time:.1f}s")


if __name__ == "__main__":
    typer.run(prepare)
