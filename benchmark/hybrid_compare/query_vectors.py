"""
Query vectors shared by every engine, so all engines search with exactly the same floats and embedding time is
never part of a measured query.

Cached as data/<dataset>/stella_400m_queries_<prompt|noprompt>.npz (ids + vectors). `prompt` uses stella's query
instruction (TextType.QUERY); `noprompt` encodes the query like a document, as the ClickHouse scripts do.
"""
import os
from typing import Dict, Tuple

import numpy as np
from beir.datasets.data_loader import GenericDataLoader
from wasabi import msg

from benchmark.search import TextType
from benchmark.search.vectorizers import get_vectorizer


def cache_path(data_path: str, query_prompt: bool) -> str:
    return os.path.join(data_path, f"stella_400m_queries_{'prompt' if query_prompt else 'noprompt'}.npz")


def load_dataset(data_path: str, split: str = "test") -> Tuple[dict, dict]:
    """(queries, qrels) for the split; queries limited to those with judgements, like GenericDataLoader."""
    _, queries, qrels = GenericDataLoader(data_folder=data_path).load(split=split)
    return queries, qrels


def get_query_vectors(data_path: str, query_prompt: bool, split: str = "test") -> Dict[str, np.ndarray]:
    path = cache_path(data_path, query_prompt)
    queries, _ = load_dataset(data_path, split)
    if os.path.exists(path):
        data = np.load(path)
        cached = dict(zip(data["ids"].tolist(), data["vectors"]))
        if set(queries) <= set(cached):
            return {qid: cached[qid] for qid in queries}
    msg.info(f"Encoding {len(queries)} queries (query_prompt={query_prompt}) -> {path}")
    vectorizer = get_vectorizer("stella-400m-onnx")
    text_type = TextType.QUERY if query_prompt else TextType.DOCUMENT
    ids = list(queries)
    vectors = np.stack([np.asarray(vectorizer.encode(queries[q], text_type=text_type), dtype=np.float32)
                        for q in ids])
    np.savez(path, ids=np.array(ids), vectors=vectors)
    return dict(zip(ids, vectors))
