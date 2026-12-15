"""
Exact (brute-force) cosine top-k from the saved document embeddings: the ground truth for ANN recall.

    python -m benchmark.hybrid_compare.exact data/trec-covid --query-prompt --out runs/trec-covid_exact_prompt.json
"""
import json

import numpy as np
import typer
from wasabi import msg

from benchmark.hybrid_compare.query_vectors import get_query_vectors


def exact(data_path: str, out: str = typer.Option(...), query_prompt: bool = True, top_k: int = 100, split: str = "test"):
    with open(f"{data_path}/corpus.jsonl") as f:
        ids = [json.loads(line)["_id"] for line in f]
    docs = np.load(f"{data_path}/stella_400m_embeddings.npy").astype(np.float32)
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    run = {}
    for qid, vec in get_query_vectors(data_path, query_prompt, split).items():
        v = vec / np.linalg.norm(vec)
        sims = docs @ v
        top = np.argpartition(-sims, top_k)[:top_k]
        top = top[np.argsort(-sims[top], kind="stable")]
        run[qid] = [[ids[i], float(sims[i])] for i in top]
    with open(out, "w") as f:
        json.dump({"engine": "exact", "mode": "vector", "query_prompt": query_prompt, "rounds": [run]}, f)
    msg.good(f"Exact top-{top_k} for {len(run)} queries -> {out}")


if __name__ == "__main__":
    typer.run(exact)
