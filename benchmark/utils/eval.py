from datetime import datetime
from typing import Dict, Tuple, List, Optional

import pandas as pd
import pytrec_eval
from beir.retrieval.custom_metrics import mrr, recall_cap, hole, top_k_accuracy
from wasabi import msg


def get_metric_evaluation_row(metric_evaluation, metric_name, k_values):
    row = {"metric": metric_name}
    for k in k_values:
        row["k={}".format(k)] = metric_evaluation["{}@{}".format(row["metric"], k)]

    return row


def evaluate_standard(qrels: Dict[str, Dict[str, int]],
                      results: Dict[str, Dict[str, float]],
                      k_values: List[int]) -> Tuple[
    Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float]]:
    ndcg = {}
    _map = {}
    recall = {}
    precision = {}

    for k in k_values:
        ndcg[f"NDCG@{k}"] = 0.0
        _map[f"MAP@{k}"] = 0.0
        recall[f"Recall@{k}"] = 0.0
        precision[f"P@{k}"] = 0.0

    map_string = "map_cut." + ",".join([str(k) for k in k_values])
    ndcg_string = "ndcg_cut." + ",".join([str(k) for k in k_values])
    recall_string = "recall." + ",".join([str(k) for k in k_values])
    precision_string = "P." + ",".join([str(k) for k in k_values])
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {map_string, ndcg_string, recall_string, precision_string})
    scores = evaluator.evaluate(results)

    for query_id in scores.keys():
        for k in k_values:
            ndcg[f"NDCG@{k}"] += scores[query_id]["ndcg_cut_" + str(k)]
            _map[f"MAP@{k}"] += scores[query_id]["map_cut_" + str(k)]
            recall[f"Recall@{k}"] += scores[query_id]["recall_" + str(k)]
            precision[f"P@{k}"] += scores[query_id]["P_" + str(k)]

    for k in k_values:
        ndcg[f"NDCG@{k}"] = round(ndcg[f"NDCG@{k}"] / len(scores), 5)
        _map[f"MAP@{k}"] = round(_map[f"MAP@{k}"] / len(scores), 5)
        recall[f"Recall@{k}"] = round(recall[f"Recall@{k}"] / len(scores), 5)
        precision[f"P@{k}"] = round(precision[f"P@{k}"] / len(scores), 5)

    return ndcg, _map, recall, precision


def evaluate_custom(qrels: Dict[str, Dict[str, int]],
                    results: Dict[str, Dict[str, float]],
                    k_values: List[int], metric: str) -> Tuple[Dict[str, float]]:
    if metric.lower() in ["mrr", "mrr@k", "mrr_cut"]:
        return mrr(qrels, results, k_values)

    elif metric.lower() in ["recall_cap", "r_cap", "r_cap@k"]:
        return recall_cap(qrels, results, k_values)

    elif metric.lower() in ["hole", "hole@k"]:
        return hole(qrels, results, k_values)

    elif metric.lower() in ["acc", "top_k_acc", "accuracy", "accuracy@k", "top_k_accuracy"]:
        return top_k_accuracy(qrels, results, k_values)


def print_combined_ndcg(all_ndcg: Dict[str, Dict[str, float]], k_values: List[int]):
    """Print a combined NDCG summary table for all evaluated tables/indexes."""
    rows = []
    for table_name, ndcg_dict in all_ndcg.items():
        row = {"table": table_name}
        for k in k_values:
            row[f"k={k}"] = ndcg_dict.get(f"NDCG@{k}", 0.0)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.index += 1
    msg.divider("Combined NDCG Results")
    print(df.to_markdown())


METRIC_ORDER = {"NDCG": 0, "MAP": 1, "Recall": 2, "P": 3, "MRR": 4, "R_cap": 5, "Hole": 6, "Accuracy": 7}


def _per_query_metrics(qrels: Dict[str, Dict[str, int]],
                       results: Dict[str, Dict[str, float]],
                       k_values: List[int]) -> Dict[str, Dict[str, float]]:
    """Per-query NDCG/MAP/Recall/P (pytrec_eval) plus MRR, R_cap, Hole, Accuracy."""
    ks = ",".join(str(k) for k in k_values)
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {f"map_cut.{ks}", f"ndcg_cut.{ks}", f"recall.{ks}", f"P.{ks}"})
    names = {"ndcg_cut": "NDCG", "map_cut": "MAP", "recall": "Recall", "P": "P"}
    per_query = {}
    for qid, q_scores in evaluator.evaluate(results).items():
        row = {}
        for key, val in q_scores.items():
            base, k = key.rsplit("_", 1)
            row[f"{names.get(base, base)}@{k}"] = val
        judged = qrels.get(qid, {})
        relevant = {d for d, s in judged.items() if s > 0}
        ranked = [d for d, _ in sorted(results.get(qid, {}).items(), key=lambda x: x[1], reverse=True)]
        for k in k_values:
            top_k = ranked[:k]
            hits = [d for d in top_k if d in relevant]
            row[f"MRR@{k}"] = next((1.0 / (r + 1) for r, d in enumerate(top_k) if d in relevant), 0.0)
            row[f"Accuracy@{k}"] = 1.0 if hits else 0.0
            denom = min(len(relevant), k)
            row[f"R_cap@{k}"] = len(hits) / denom if denom else 0.0
            row[f"Hole@{k}"] = sum(d not in judged for d in top_k) / k if k else 0.0
        per_query[qid] = row
    return per_query


def _write_per_query_log(qrels, results, k_values, queries, query_tokens, top_doc_metadata, log_file):
    rows = []
    for qid, metrics in _per_query_metrics(qrels, results, k_values).items():
        row = {"query_id": qid, "query_text": queries.get(qid, "UNKNOWN")}
        if query_tokens:
            row["query_tokens"] = query_tokens.get(qid, "")
        if top_doc_metadata and qid in top_doc_metadata:
            row["top_1_title_tokens"] = top_doc_metadata[qid].get("title_tokens", "")
            row["top_1_content_tokens"] = top_doc_metadata[qid].get("content_tokens", "")
        row.update(metrics)
        rows.append(row)
    if not rows:
        return

    df = pd.DataFrame(rows)
    base_cols = [c for c in ["query_id", "query_text", "query_tokens", "top_1_title_tokens", "top_1_content_tokens"]
                 if c in df.columns]

    def sort_key(col):
        name, _, k = col.partition("@")
        return (METRIC_ORDER.get(name, 99), int(k) if k.isdigit() else 0)

    df = df[base_cols + sorted([c for c in df.columns if c not in base_cols], key=sort_key)]
    ndcg_cols = [c for c in df.columns if c.startswith("NDCG@")]
    if ndcg_cols:
        df = df.sort_values(by=ndcg_cols[-1], ascending=True)  # worst queries first

    path = log_file.replace(".csv", f"_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    msg.info(f"Saving per-query performance metrics to {path}")
    df.to_csv(path, index=False)


def evaluate_all(qrels: Dict[str, Dict[str, int]],
                 results: Dict[str, Dict[str, float]],
                 k_values: List[int],
                 metrics: List[str] = ["mrr", "recall_cap", "hole", "accuracy"],
                 queries: Optional[Dict[str, str]] = None,
                 query_tokens: Optional[Dict[str, str]] = None,
                 top_doc_metadata: Optional[Dict[str, Dict[str, str]]] = None,
                 log_file: str = "benchmark_query_metrics.csv") -> Dict[str, float]:
    """
    Prints the full metrics table and returns the NDCG dict.
    If `queries` is given, also writes per-query metrics (worst NDCG first) to a timestamped CSV based on `log_file`.
    """
    ndcg, _map, recall, precision = evaluate_standard(qrels, results, k_values)
    metric_evaluations = list()
    metric_evaluations.append(get_metric_evaluation_row(ndcg, "NDCG", k_values))
    metric_evaluations.append(get_metric_evaluation_row(_map, "MAP", k_values))
    metric_evaluations.append(get_metric_evaluation_row(recall, "Recall", k_values))
    metric_evaluations.append(get_metric_evaluation_row(precision, "P", k_values))

    if queries:
        _write_per_query_log(qrels, results, k_values, queries, query_tokens, top_doc_metadata, log_file)

    # TEMP WORKAROUND FOR https://github.com/UKPLab/beir/issues/70
    query_ids = set([query_id for query_id in qrels])
    result_query_ids = [query_id for query_id, doc_scores in results.items()]
    for query_id in query_ids:
        if query_id not in result_query_ids:
            results[query_id] = {}

    for metric in metrics:
        msg.info()
        metric_result = evaluate_custom(qrels, results, k_values, metric=metric)
        metric_name = None
        for k in metric_result.keys():
            metric_name = k.split("@")[0]
            break

        metric_evaluations.append(get_metric_evaluation_row(metric_result, metric_name, k_values))

    metrics_df = pd.DataFrame(data=metric_evaluations)
    print(metrics_df.to_markdown())
    return ndcg
