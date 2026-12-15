"""
Do repeated loads of the same data return the same vector-search documents?

Give the saved runs of one engine/mode from different loads (round 1 of each file is used) and, optionally, the
exact brute-force run. Reports, averaged over queries:
    overlap@k         |top-k(load i) ∩ top-k(load j)| / k, over every pair of loads
    identical@k       share of queries whose top-k ids are identical *in order* across all loads
    recall@k vs exact |top-k(load) ∩ exact top-k| / k, per load

    python -m benchmark.hybrid_compare.stability runs/a_load1.json runs/a_load2.json runs/a_load3.json \
        --exact runs/exact_prompt.json
"""
from itertools import combinations
import json
from typing import List, Optional

import typer


def top_ids(path: str) -> dict:
    with open(path) as f:
        run = json.load(f)["rounds"][0]
    return {q: [d for d, _ in hits] for q, hits in run.items()}


def stability(runs: List[str], exact: Optional[str] = typer.Option(None, help="Exact brute-force run JSON"),
              k_values: List[int] = typer.Option([10, 100], "--k")):
    loads = [top_ids(p) for p in runs]
    queries = sorted(set.intersection(*(set(l) for l in loads)))
    ref = top_ids(exact) if exact else None
    print(f"{len(loads)} loads, {len(queries)} queries")
    for k in k_values:
        line = [f"k={k}:"]
        if len(loads) > 1:
            pairs = list(combinations(range(len(loads)), 2))
            overlap = sum(len(set(loads[i][q][:k]) & set(loads[j][q][:k])) / k
                          for i, j in pairs for q in queries) / (len(pairs) * len(queries))
            identical = sum(all(l[q][:k] == loads[0][q][:k] for l in loads) for q in queries) / len(queries)
            line += [f"overlap {overlap:.4f}", f"identical {identical:.4f}"]
        if ref:
            recalls = [sum(len(set(l[q][:k]) & set(ref[q][:k])) / k for q in queries) / len(queries)
                       for l in loads]
            line.append("recall vs exact " + " / ".join(f"{r:.4f}" for r in recalls))
        print("  ".join(line))


if __name__ == "__main__":
    typer.run(stability)
