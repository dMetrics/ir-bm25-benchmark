"""
Shared helpers for the SereneDB evaluate_* scripts.

Naming convention (set by prepare.py / prepare_hybrid.py):
    table       <table_name>
    index       <table_name>_idx       (inverted index: BM25 on title/content, ANN on vector)
    dictionary  <table_name>_en_dict   (lowercase -> ES English stop words -> English stemmer)
"""
import re
import sys
import time
from typing import Callable, Dict, List, Optional, Tuple

from beir.datasets.data_loader import GenericDataLoader
from tqdm import tqdm
from wasabi import msg

from benchmark.search import Vectorizer, TextType
from benchmark.search.vectorizers import get_vectorizer
from benchmark.serenedb.prepare import connect
from benchmark.utils.eval import evaluate_all, print_combined_ndcg

VECTOR_DIMS = 1024  # stella-400m

_vectorizer: Optional[Vectorizer] = None


def index_of(table_name: str) -> str:
    return f"{table_name}_idx"


def dict_of(table_name: str) -> str:
    return f"{table_name}_en_dict"


def clean_query(text: str) -> str:
    """Strip characters that have meaning in tsquery syntax; tokenising/stemming is done by the index dictionary."""
    return re.sub(r"[^A-Za-z0-9\s]", " ", text or "").strip()


def get_query_vector(text: str, query_prompt: bool = False) -> List[float]:
    """
    stella-400m embedding. The ClickHouse scripts encode queries as DOCUMENT (no instruction prompt), so that is
    the default here too for comparable numbers; pass query_prompt=True to use stella's query instruction.
    """
    global _vectorizer
    if _vectorizer is None:
        _vectorizer = get_vectorizer("stella-400m-onnx")
    text_type = TextType.QUERY if query_prompt else TextType.DOCUMENT
    return [float(x) for x in _vectorizer.encode(text, text_type=text_type)]


def text_match(title_boost: float) -> str:
    """WHERE clause matching title OR content. Takes two params: title text, content text."""
    title = "title @@ %s" if title_boost == 1.0 else f"title @@ (%s::tsquery ^ {title_boost})"
    return f"({title} OR content @@ %s)"


# A builder turns (query_id, query_text) into (sql, params), or None to skip the query.
QueryBuilder = Callable[[str, str], Optional[Tuple[str, tuple]]]


def run_queries(conn, table_name: str, queries: Dict[str, str], build: QueryBuilder, qrels, k_values: List[int],
                log_file: str) -> dict:
    results = dict()
    query_tokens_map = dict()
    top_doc_map = dict()
    total_query_time = 0.0
    num_queries = 0
    dict_name = dict_of(table_name)

    for query_id, query_text in tqdm(queries.items()):
        built = build(query_id, query_text)
        if built is None:
            continue
        sql, params = built

        try:
            start_q = time.time()
            rows = conn.execute(sql, params).fetchall()
            total_query_time += time.time() - start_q
            num_queries += 1
        except Exception as e:
            msg.fail(f"Query failed: {e} and query is {query_text}")
            continue

        hits = {}
        for i, (doc_id, score) in enumerate(rows):
            hits[doc_id] = float(score)
            if i == 0:
                top_doc_map[query_id] = doc_id
        results[query_id] = hits

        try:
            query_tokens_map[query_id] = str(
                conn.execute("SELECT ts_lexize(%s, %s)", (dict_name, clean_query(query_text))).fetchone()[0])
        except Exception:
            pass

    if num_queries > 0:
        msg.info(f"Average Query Time: {total_query_time / num_queries:.4f} seconds ({num_queries} queries)")
    else:
        msg.warn("No queries were executed successfully.")

    if not results:
        msg.fail("No results returned.")
        return {}

    msg.info("Fetching tokens for top-1 documents...")
    top_doc_metadata = {}
    try:
        rows = conn.execute(
            f"SELECT _id, ts_lexize(%s, title), ts_lexize(%s, content) FROM {table_name} WHERE _id = ANY(%s)",
            (dict_name, dict_name, list(set(top_doc_map.values())))).fetchall()
        lookup = {d: {"title_tokens": str(t), "content_tokens": str(c)} for d, t, c in rows}
        top_doc_metadata = {qid: lookup[did] for qid, did in top_doc_map.items() if did in lookup}
    except Exception as e:
        msg.warn(f"Failed to fetch top doc tokens: {e}")

    msg.info(f"Calculating Metrics for {table_name}...")
    return evaluate_all(qrels, results, k_values, queries=queries, query_tokens=query_tokens_map,
                        top_doc_metadata=top_doc_metadata, log_file=log_file)


def run_all(
        name: str,
        make_builder: Callable[[object, str], QueryBuilder],
        data_paths: str,
        splits: str,
        table_names: str,
        k_values: List[int],
        database: str,
        host: str,
        port: int,
        username: str,
        password: str,
        session_settings: Optional[Dict[str, object]] = None,
):
    """
    Evaluate one or more datasets. data_paths / splits / table_names are comma-separated and zipped together,
    e.g. --data-paths "data/trec-covid,data/nfcorpus" --splits test --table-names "trec_covid,nfcorpus".
    make_builder(conn, table_name) returns the per-query SQL builder for that table.
    """
    start = time.time()

    data_path_list = [p.strip() for p in data_paths.split(",")]
    split_list = [s.strip() for s in splits.split(",")]
    table_name_list = [t.strip() for t in table_names.split(",")]

    if len(data_path_list) != len(table_name_list):
        msg.fail(f"Mismatch: {len(data_path_list)} data_paths vs {len(table_name_list)} table_names. Must be equal.")
        sys.exit(1)
    if len(split_list) == 1 and len(data_path_list) > 1:
        split_list = split_list * len(data_path_list)
    elif len(split_list) != len(data_path_list):
        msg.fail(f"Mismatch: {len(split_list)} splits vs {len(data_path_list)} data_paths.")
        sys.exit(1)

    conn = connect(host, port, username, password, database)
    for key, value in (session_settings or {}).items():
        conn.execute(f"SET {key} = {value}")

    all_ndcg = {}
    for data_path, split, table_name in zip(data_path_list, split_list, table_name_list):
        msg.divider(f"Evaluating: {table_name}")
        msg.info(f"Loading BEIR data from {data_path}...")
        corpus, queries, qrels = GenericDataLoader(data_folder=data_path).load(split=split)

        log_file = f"benchmark_serenedb_{name}_{table_name.replace('.', '_')}.csv"
        ndcg = run_queries(conn, table_name, queries, make_builder(conn, table_name), qrels, k_values, log_file)
        if ndcg:
            all_ndcg[table_name] = ndcg

    if len(all_ndcg) > 1:
        print_combined_ndcg(all_ndcg, k_values)
    elif not all_ndcg:
        msg.fail("No successful evaluations.")

    minutes, seconds = divmod(time.time() - start, 60)
    print(f"Time taken to evaluate: {int(minutes)} minutes and {seconds:.2f} seconds")
