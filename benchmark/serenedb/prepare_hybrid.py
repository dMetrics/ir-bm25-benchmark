import os
import time

import numpy as np
import typer
from tqdm import tqdm
from wasabi import msg

from benchmark.search import Vectorizer, TextType
from benchmark.search.vectorizers import get_vectorizer
from benchmark.serenedb.prepare import (
    DEFAULT_STOP_WORDS_FILE, connect, create_index, create_schema, load_stop_words, read_data, take,
)

VECTOR_DIMS = 1024  # stella-400m


def prepare(
        data_file: str,
        table_name: str = "trec_covid_hybrid",
        index_name: str = "",
        database: str = "postgres",
        create_table: bool = True,
        recreate: bool = False,
        stop_words_file: str = DEFAULT_STOP_WORDS_FILE,
        embeddings_file: str = "",
        insert_batch_size: int = 1000,
        embed_batch_size: int = 16,
        vector_index: str = "hnsw",
        hnsw_m: int = 32,
        hnsw_ef_construction: int = 200,
        host: str = "localhost",
        port: int = 7890,
        username: str = "postgres",
        password: str = ""
):
    """
    Loads BEIR corpus JSONL with stella-400m document embeddings into SereneDB.
    One inverted index covers BM25 on title + content and an ANN (cosine) index on `vector`.

    --embeddings-file: .npy written by `python -m benchmark.serenedb.embed` (row i = line i of DATA_FILE).
    Without it, documents are embedded here in batches of --embed-batch-size (nothing is saved).
    """
    index_name = index_name or f"{table_name}_idx"
    dict_name = f"{table_name}_en_dict"
    embeddings = None
    vectorizer = None
    if embeddings_file:
        embeddings = np.load(embeddings_file, mmap_mode="r")
        if os.path.exists(embeddings_file + ".progress"):
            msg.fail(f"{embeddings_file} is incomplete; finish `benchmark.serenedb.embed` first.")
            raise typer.Exit(1)
        msg.info(f"Using precomputed embeddings {embeddings_file} {embeddings.shape}")
    else:
        vectorizer: Vectorizer = get_vectorizer("stella-400m-onnx")
    conn = connect(host, port, username, password, database)

    if create_table:
        create_schema(conn, table_name, dict_name, load_stop_words(stop_words_file), recreate,
                      vector_dims=VECTOR_DIMS)

    start_time = time.time()
    embed_time = 0.0
    insert_time = 0.0
    total_inserted = 0
    data_generator = read_data(data_file)

    with conn.cursor() as cur:
        while True:
            batch_raw = take(insert_batch_size, data_generator)
            if not batch_raw:
                break

            t0 = time.time()
            if embeddings is not None:
                if total_inserted + len(batch_raw) > embeddings.shape[0]:
                    msg.fail(f"{embeddings_file} has {embeddings.shape[0]} rows, fewer than the corpus.")
                    raise typer.Exit(1)
                vectors = embeddings[total_inserted:total_inserted + len(batch_raw)]
            else:
                texts = [f"{d.get('title', '')} {d.get('text', '')}".strip() for d in batch_raw]
                vectors = []
                for i in tqdm(range(0, len(texts), embed_batch_size), desc="embedding", leave=False):
                    vectors.extend(vectorizer.encode_batch(texts[i:i + embed_batch_size],
                                                           text_type=TextType.DOCUMENT))
            embed_time += time.time() - t0

            t0 = time.time()
            try:
                with conn.transaction():
                    with cur.copy(f"COPY {table_name} (_id, title, content, url, vector) FROM STDIN") as copy:
                        for doc, vec in zip(batch_raw, vectors):
                            copy.write_row((
                                doc.get("_id", ""),
                                doc.get("title", ""),
                                doc.get("text", ""),
                                doc.get("metadata", {}).get("url", ""),
                                [float(x) for x in vec],
                            ))
            except Exception as e:
                msg.fail(f"Failed to insert batch: {e}")
                break
            insert_time += time.time() - t0
            total_inserted += len(batch_raw)
            print(f"Inserted batch: {len(batch_raw)} rows. Total: {total_inserted}")

    msg.good(f"Inserted {total_inserted} documents (embedding {embed_time:.2f}s, insert {insert_time:.2f}s)")

    if create_table:
        if vector_index == "hnsw":
            vec_def = f"vector hnsw (metric = 'cosine', m = {hnsw_m}, ef_construction = {hnsw_ef_construction})"
        else:
            vec_def = "vector ivf (metric = 'cosine')"
        create_index(conn, table_name, index_name, dict_name, vector_index=vec_def)

    msg.good(f"Finished in {time.time() - start_time:.2f}s")


if __name__ == "__main__":
    typer.run(prepare)
