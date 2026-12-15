"""
Manticore hybrid table loaded from saved embeddings (no re-embedding).

Text settings are the same as `prepare.py --index-es-like` (the `<dataset>_es_like1` BM25 tables); the vector column
is stella-400m (1024 dims), HNSW cosine. Row i of the .npy file is line i of the corpus (benchmark.serenedb.embed).

    python -m benchmark.manticore.prepare_hybrid_npy data/trec-covid/corpus.jsonl trec_covid_hybrid \
        --embeddings-file data/trec-covid/stella_400m_embeddings.npy --recreate
"""
import json
import sys
import time

import manticoresearch
import numpy as np
import typer
from manticoresearch.rest import ApiException
from wasabi import msg

VECTOR_DIMS = 1024


def read_docs(data_file: str):
    with open(data_file) as f:
        for line in f:
            yield json.loads(line)


def prepare(data_file: str,
            index_name: str,
            embeddings_file: str = typer.Option(..., help="stella-400m .npy from benchmark.serenedb.embed"),
            recreate: bool = False,
            stop_words: str = "en",
            hnsw_m: int = 16,
            hnsw_ef_construction: int = 200,
            insert_batch_size: int = 500,
            host: str = "http://127.0.0.1:9308"):
    vectors = np.load(embeddings_file, mmap_mode="r")
    with open(data_file) as f:
        n_docs = sum(1 for _ in f)
    if vectors.shape != (n_docs, VECTOR_DIMS):
        msg.fail(f"{embeddings_file} has shape {vectors.shape}, expected ({n_docs}, {VECTOR_DIMS})")
        sys.exit(1)

    configuration = manticoresearch.Configuration(host=host)
    with manticoresearch.ApiClient(configuration) as api_client:
        utils = manticoresearch.UtilsApi(api_client)
        if recreate:
            utils.sql(f"DROP TABLE IF EXISTS {index_name}", raw_response=True)
        body = (f"CREATE TABLE {index_name}(_id string, title text, content text, url string, "
                f"vector float_vector knn_type='hnsw' knn_dims='{VECTOR_DIMS}' hnsw_similarity='cosine' "
                f"hnsw_m='{hnsw_m}' hnsw_ef_construction='{hnsw_ef_construction}') "
                f"stopwords='{stop_words}' stopwords_unstemmed='1' morphology='stem_en' html_strip='1' "
                f"index_exact_words='1' index_field_lengths='1'")
        try:
            msg.info(utils.sql(body, raw_response=True))
        except ApiException as e:
            msg.fail(f"CREATE TABLE failed: {e}")
            sys.exit(1)

        index_api = manticoresearch.IndexApi(api_client)
        start_time = time.time()
        batch = []
        inserted = 0

        def flush_batch():
            nonlocal inserted
            if not batch:
                return
            try:
                index_api.bulk("\n".join(map(json.dumps, batch)))
            except ApiException as e:
                msg.fail(f"bulk insert failed: {e}")
                sys.exit(1)
            inserted += len(batch)
            msg.info(f"Inserted {inserted}/{n_docs}")
            batch.clear()

        for i, doc in enumerate(read_docs(data_file)):
            batch.append({"insert": {"index": index_name, "doc": {
                "_id": doc["_id"],
                "title": doc.get("title", ""),
                "content": doc.get("text", ""),
                "url": doc.get("metadata", {}).get("url", ""),
                "vector": np.asarray(vectors[i], dtype=np.float32).tolist(),
            }}})
            if len(batch) >= insert_batch_size:
                flush_batch()
        flush_batch()
        insert_s = time.time() - start_time

        # Same compaction as prepare.py: flush the RAM chunk, then merge into one disk chunk.
        utils.sql(f"FLUSH RAMCHUNK {index_name}", raw_response=True)
        time.sleep(5)
        utils.sql(f"OPTIMIZE TABLE {index_name} OPTION cutoff=1, sync=1", raw_response=True)
        msg.good(f"Inserted {inserted} documents in {insert_s:.1f}s, total with flush/optimize "
                 f"{time.time() - start_time:.1f}s")


if __name__ == "__main__":
    typer.run(prepare)
