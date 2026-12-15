"""
Run one engine / mode over a BEIR test split with the shared query vectors.

Prints the usual metric table (benchmark.utils.eval) for round 1 and the mean query time per round, checks that
every round returned the same ranked ids, and saves all rounds to --out (JSON) for benchmark.hybrid_compare.stability.

    python -m benchmark.hybrid_compare.evaluate --engine manticore --mode rrf --data-path data/trec-covid \
        --table trec_covid_hybrid --query-prompt --rounds 3 --out runs/trec-covid_manticore_rrf.json
"""
import json
from enum import Enum
from typing import List, Optional

import typer
from wasabi import msg

from benchmark.hybrid_compare.engines import ENGINES
from benchmark.hybrid_compare.query_vectors import get_query_vectors, load_dataset
from benchmark.utils.eval import evaluate_all


class Engine(str, Enum):
    serenedb = "serenedb"
    manticore = "manticore"
    clickhouse = "clickhouse"


class Mode(str, Enum):
    vector = "vector"
    rrf = "rrf"
    weighted = "weighted"


def evaluate(
        engine: Engine = typer.Option(...),
        mode: Mode = typer.Option(...),
        data_path: str = typer.Option(...),
        table: str = typer.Option(...),
        query_prompt: bool = True,
        rounds: int = 1,
        top_k: int = 100,
        window: int = 100,       # candidates per branch (rrf; weighted for SereneDB)
        rank_constant: int = 60,
        fts_weight: float = 1.0,  # rrf: BM25 branch weight
        vec_weight: float = 1.0,  # rrf: vector branch weight
        alpha: float = 0.5,      # weighted: vector weight
        weighted_window: Optional[int] = None,  # default: 100 SereneDB (docs), 2000 ClickHouse (its script)
        ef: Optional[int] = None,  # HNSW search breadth; engine default if not set
        k_values: List[int] = [1, 2, 5, 10],
        split: str = "test",
        out: Optional[str] = None,
        log_file: Optional[str] = None,
):
    queries, qrels = load_dataset(data_path, split)
    vectors = get_query_vectors(data_path, query_prompt, split)
    eng = ENGINES[engine.value](table, ef=ef)

    if mode == Mode.vector:
        def search(text, vec):
            return eng.vector(text, vec, k=top_k)
    elif mode == Mode.rrf:
        def search(text, vec):
            return eng.rrf(text, vec, window=window, rank_constant=rank_constant, k=top_k,
                           fts_weight=fts_weight, vec_weight=vec_weight)
    else:
        w = weighted_window or (2000 if engine == Engine.clickhouse else 100)

        def search(text, vec):
            return eng.weighted(text, vec, alpha=alpha, window=w, k=top_k)

    msg.info(f"{engine.value} {mode.value} on {table} ({len(queries)} queries, query_prompt={query_prompt}, "
             f"window={window}, rank_constant={rank_constant}, fts_weight={fts_weight}, "
             f"vec_weight={vec_weight}, alpha={alpha}, ef={ef}, rounds={rounds})")
    all_rounds, times = [], []
    for r in range(rounds):
        run, total, failed = {}, 0.0, 0
        for qid, text in queries.items():
            try:
                hits, t = search(text, vectors[qid])
            except Exception as e:
                failed += 1
                msg.fail(f"{qid}: {e}")
                hits, t = [], 0.0
            run[qid] = hits
            total += t
        times.append(total / max(len(queries) - failed, 1))
        all_rounds.append(run)
        msg.info(f"Round {r + 1}: Average Query Time: {times[-1] * 1000:.1f} ms ({len(queries)} queries, "
                 f"{failed} failed)")

    first = all_rounds[0]
    same = all(all([d for d, _ in rnd[q]] == [d for d, _ in first[q]] for q in first) for rnd in all_rounds[1:])
    if rounds > 1:
        msg.info(f"Rounds return identical ranked ids: {same}")
    msg.info(f"Mean query time over {rounds} round(s): {sum(times) / len(times) * 1000:.1f} ms")

    results = {q: {d: s for d, s in hits} for q, hits in first.items()}
    evaluate_all(qrels, results, k_values,
                 **({"queries": queries, "log_file": log_file} if log_file else {}))

    if out:
        with open(out, "w") as f:
            json.dump({"engine": engine.value, "mode": mode.value, "table": table, "query_prompt": query_prompt,
                       "window": window, "rank_constant": rank_constant, "alpha": alpha, "ef": ef,
                       "times_ms": [t * 1000 for t in times], "rounds_identical": same,
                       "rounds": all_rounds}, f)
        msg.good(f"Saved {rounds} round(s) -> {out}")


if __name__ == "__main__":
    typer.run(evaluate)
