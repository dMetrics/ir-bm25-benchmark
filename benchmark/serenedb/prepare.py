import json
import os
import sys
import time
from itertools import islice
from typing import List

import psycopg
import typer
from wasabi import msg

# Stop words used by the Elasticsearch English analyzer (same file as benchmark/clickhouse/data).
DEFAULT_STOP_WORDS_FILE = os.path.join(os.path.dirname(__file__), "data", "elasticsearch_en_stop_words")


def take(n, iterable):
    return list(islice(iterable, n))


def read_data(data_file: str):
    with open(data_file) as corpus_file:
        for line in corpus_file:
            yield json.loads(line)


def load_stop_words(stop_words_file: str) -> List[str]:
    if not stop_words_file:
        return []
    with open(stop_words_file) as f:
        return [w.strip() for w in f if w.strip()]


def connect(host: str, port: int, username: str, password: str, database: str):
    try:
        conn = psycopg.connect(
            host=host, port=port, user=username, password=password or None, dbname=database,
            autocommit=True, connect_timeout=600,
        )
        msg.good(f"Connected to SereneDB at {host}:{port} ({conn.execute('SELECT version()').fetchone()[0]})")
        return conn
    except Exception as e:
        msg.fail(f"Connection failed: {e}")
        sys.exit(1)


def dictionary_ddl(dict_name: str, stop_words: List[str]) -> str:
    """
    ES-English-analyzer-like pipeline: lowercase -> stop words -> English stemmer.
    frequency + norm are needed for BM25 (tf and length normalisation, b > 0).
    """
    stages = ["split_text(case := 'lower')"]
    if stop_words:
        sw = ", ".join("'" + w.replace("'", "''") + "'" for w in stop_words)
        stages.append(f"remove_stopwords([{sw}])")
    stages.append("stem_words('en_US.UTF-8')")
    return f"CREATE TEXT SEARCH DICTIONARY {dict_name} AS {' | '.join(stages)} WITH (frequency, position, norm)"


def create_schema(conn, table_name: str, dict_name: str, stop_words: List[str], recreate: bool,
                  vector_dims: int = 0, top_k_scorer: str = "bm25(1.2, 0.75)"):
    if recreate:
        conn.execute(f"DROP TABLE IF EXISTS {table_name} CASCADE")
        conn.execute(f"DROP TEXT SEARCH DICTIONARY IF EXISTS {dict_name}")

    try:
        conn.execute(dictionary_ddl(dict_name, stop_words))
        msg.info(f"Created text search dictionary {dict_name}")
    except psycopg.Error as e:
        msg.warn(f"Dictionary {dict_name} not created (may already exist): {e}")

    vector_col = f", vector FLOAT[{vector_dims}]" if vector_dims else ""
    ddl = f"""
    CREATE TABLE IF NOT EXISTS {table_name}
    (
        _id VARCHAR PRIMARY KEY,
        title VARCHAR,
        content VARCHAR,
        url VARCHAR{vector_col}
    )
    WITH (optimize_top_k = '{top_k_scorer}')
    """
    conn.execute(ddl)
    msg.info(f"Ensured table {table_name} exists.")


def create_index(conn, table_name: str, index_name: str, dict_name: str, vector_index: str = ""):
    cols = f"_id, title {dict_name}, content {dict_name}"
    if vector_index:
        cols += f", {vector_index}"
    start = time.time()
    conn.execute(f"CREATE INDEX IF NOT EXISTS {index_name} ON {table_name} USING inverted ({cols})")
    msg.good(f"Created inverted index {index_name} in {time.time() - start:.2f}s")


def prepare(
        data_file: str,
        table_name: str = "trec_covid",
        index_name: str = "",
        database: str = "postgres",
        create_table: bool = True,
        recreate: bool = False,
        stop_words_file: str = DEFAULT_STOP_WORDS_FILE,
        insert_batch_size: int = 10000,
        top_k_scorer: str = "bm25(1.2, 0.75)",
        host: str = "localhost",
        port: int = 7890,
        username: str = "postgres",
        password: str = ""
):
    """
    Reads BEIR corpus JSONL and loads it into SereneDB with a BM25 inverted index on title + content.
    The index is queried as `<table>_idx` unless --index-name is given.

    --top-k-scorer sets the table's optimize_top_k (WAND pruning). Pruning only applies when the query's BM25 b
    matches it, so keep it in line with evaluate.py --b (the tuned settings keep b = 0.75, the default).
    """
    index_name = index_name or f"{table_name}_idx"
    dict_name = f"{table_name}_en_dict"
    conn = connect(host, port, username, password, database)

    if create_table:
        create_schema(conn, table_name, dict_name, load_stop_words(stop_words_file), recreate,
                      top_k_scorer=top_k_scorer)

    start_time = time.time()
    total_inserted = 0
    data_generator = read_data(data_file)

    with conn.cursor() as cur:
        while True:
            batch_raw = take(insert_batch_size, data_generator)
            if not batch_raw:
                break
            try:
                with conn.transaction():
                    with cur.copy(f"COPY {table_name} (_id, title, content, url) FROM STDIN") as copy:
                        for doc in batch_raw:
                            copy.write_row((
                                doc.get("_id", ""),
                                doc.get("title", ""),
                                doc.get("text", ""),
                                doc.get("metadata", {}).get("url", ""),
                            ))
                total_inserted += len(batch_raw)
                print(f"Inserted batch: {len(batch_raw)} rows. Total: {total_inserted}")
            except Exception as e:
                msg.fail(f"Failed to insert batch: {e}")
                break

    msg.good(f"Inserted {total_inserted} documents in {time.time() - start_time:.2f}s")

    if create_table:
        create_index(conn, table_name, index_name, dict_name)

    msg.good(f"Finished in {time.time() - start_time:.2f}s")


if __name__ == "__main__":
    typer.run(prepare)
