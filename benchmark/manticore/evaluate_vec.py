from typing import List
import json
import time
import logging
import manticoresearch
import typer
from tabulate import tabulate
from beir.datasets.data_loader import GenericDataLoader
from manticoresearch.rest import ApiException
from tqdm import tqdm

from benchmark.search import Vectorizer, TextType
from benchmark.search.vectorizers import get_vectorizer

# ---------------- LOGGING ----------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

# ---------------- VECTOR ----------------
vectorizer: Vectorizer = get_vectorizer("stella-400m-onnx")


def format_vector(vec: List[float]) -> str:
    return "(" + ",".join(map(str, vec)) + ")"


def get_vectors(text: str):
    return vectorizer.encode(text, text_type=TextType.DOCUMENT).tolist()


def evaluate(
    data_path: str,
    split: str,
    index_names: List[str],   # 🔥 multiple indexes
    host: str = "http://research-01.dmetrics.internal:9308",
    max_queries: int = 5,
    top_k: int = 30
):
    logger.info("Loading dataset...")
    _, queries, _ = GenericDataLoader(data_folder=data_path).load(split=split)

    configuration = manticoresearch.Configuration(host=host)

    # --- Limit queries ---
    limited_queries = list(queries.items())[:max_queries]

    # --- Store results per index ---
    all_results = {idx: {} for idx in index_names}

    for query_id, query in tqdm(limited_queries):
        logger.info(f"\n🔍 Query {query_id}: {query}")

        vec = get_vectors(query)
        vectors = format_vector(vec)

        for index_name in index_names:
            logger.info(f"Running on index: {index_name}")

            with manticoresearch.ApiClient(configuration) as api_client:
                api_instance = manticoresearch.UtilsApi(api_client)

                body = f"""
                SELECT _id, knn_dist() AS score
                FROM {index_name}
                WHERE knn(vector, 50, {vectors}, {{ef=2000}})
                LIMIT {top_k}
                """

                try:
                    response = api_instance.sql(body, raw_response=True)
                    rows = response[0].get("data", [])

                    all_results[index_name][query_id] = rows

                    logger.info(f"{index_name}: {len(rows)} results")

                except ApiException as e:
                    logger.error(f"{index_name} failed: {e}")
                    all_results[index_name][query_id] = []

    # =========================
    # 🔥 BUILD COMPARISON TABLE
    # =========================

    table_data = []

    for query_id, query in limited_queries:
        for rank in range(top_k):
            row = [query_id, rank + 1]

            for index_name in index_names:
                results = all_results[index_name].get(query_id, [])

                if rank < len(results):
                    doc = results[rank]
                    row.append(doc["_id"])
                    row.append(doc["score"])
                else:
                    row.append("")
                    row.append("")

            table_data.append(row)

    # --- Headers ---
    headers = ["Query ID", "Rank"]
    for idx in index_names:
        headers.append(f"{idx}_doc")
        headers.append(f"{idx}_score")

    print("\n🔥 Side-by-Side Index Comparison\n")
    print(tabulate(table_data, headers=headers, tablefmt="pretty"))


if __name__ == "__main__":
    typer.run(evaluate)