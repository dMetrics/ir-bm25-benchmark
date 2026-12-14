import json
import re
import sys
from typing import List, Dict

import clickhouse_connect
import typer
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer
from beir.datasets.data_loader import GenericDataLoader
from benchmark.utils.eval import evaluate_all
from tqdm import tqdm
from wasabi import msg

# --- 1. NLP SETUP (Must match your ingestion logic) ---
# We use the same preprocessing so query tokens match index tokens
try:
    stop_words = set(stopwords.words('english'))
except LookupError:
    nltk.download('stopwords')
    nltk.download('wordnet')
    stop_words = set(stopwords.words('english'))

lemmatizer = WordNetLemmatizer()
stemmer = PorterStemmer()
# Force load
lemmatizer.lemmatize("warmup")


def process_query(text: str) -> List[str]:
    """
     Tokenizes, removes stop words, lemmatizes, and stems.
     Returns: (list_of_tokens, token_count)
     """
    if not text:
        return [], 0

    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)

    words = nltk.word_tokenize(text.lower())
    processed = []
    for word in words:
        if word.isalnum() and word not in stop_words:
            # 1. Lemmatize ("better" -> "good")
            lemma = lemmatizer.lemmatize(word)
            # 2. Stem ("running" -> "run")
            stem = stemmer.stem(lemma)
            processed.append(stem)

    return processed


# --- 2. CLICKHOUSE STATS FETCHER ---
def get_index_stats(client, table_name):
    """
    Fetch global stats (N, avgdl) ONCE before the loop.
    This makes the per-query SQL much faster.
    """
    try:
        res = client.query(f"""
            SELECT 
                count() as N, 
                avg(title_len) as avg_title, 
                avg(content_len) as avg_content 
            FROM {table_name}
        """)
        row = res.result_rows[0]
        return {
            "N": float(row[0]),
            "avg_title": float(row[1]) if row[1] else 1.0,
            "avg_content": float(row[2]) if row[2] else 1.0
        }
    except Exception as e:
        msg.fail(f"Could not fetch index stats: {e}")
        sys.exit(1)


# --- 3. EVALUATION FUNCTION ---
def evaluate(
        data_path: str,
        split: str,
        index_name: str="lis.nfcorpus_hybrid",
        k_values: List[int] = [1, 2, 5, 10],
        host: str = "research-02.dmetrics.internal",
        port: int = 18123,
        username: str = "default",
        password: str = "default"
):
    # 1. Load Data
    msg.info(f"Loading BEIR data from {data_path}...")
    corpus, queries, qrels = GenericDataLoader(data_folder=data_path).load(split=split)

    # 2. Connect to ClickHouse
    try:
        client = clickhouse_connect.get_client(
            host=host, port=port, username=username, password=password,connect_timeout=600,compress=True
        )
        client.query("SET max_execution_time = 60")
        msg.good("Connected to ClickHouse")
    except Exception as e:
        msg.fail(f"Connection failed: {e}")
        sys.exit(1)

    # 3. Get Global Stats
    stats = get_index_stats(client, index_name)
    msg.info(
        f"Index Stats: N={int(stats['N'])}, AvgDL(Title)={stats['avg_title']:.1f}, AvgDL(Content)={stats['avg_content']:.1f}")

    # 4. Search Loop
    results = dict()

    # BM25 Tunable Parameters
    k1 = 1.2
    b = 0.75

    msg.info("Starting Search Loop...")
    for query_id, query_text in tqdm(queries.items()):

        updated_query= query_text.replace("'", "''")

        q_tokens = process_query(query_text)
        if not q_tokens:
            continue

        # Format tokens for SQL: ['term1', 'term2']
        q_tokens_sql = "[" + ",".join([f"'{t}'" for t in q_tokens]) + "]"
        limit_k = 1500

        # --- FIXED SQL QUERY ---
        # 1. We moved IDF calculation into the SELECT clause to avoid correlated subqueries.
        # 2. We use 'stats.df_title' directly from the joined table.
        sql = f"""
                WITH 
                    {q_tokens_sql} AS query_tokens,
                    {stats['N']} AS N,
                    {k1} AS k1,
                    {b} AS b,
                    {stats['avg_title']} AS avg_title,
                    {stats['avg_content']} AS avg_content

                SELECT 
                    _id,
                    -- 1. Calculate the Base BM25 Score (Sum of term scores)
                    sum(
                        (
                            if(tf_title > 0,
                                (log(1 + (N - stats.df_title + 0.5) / (stats.df_title + 0.5))) * (((k1 + 1) * tf_title) / (k1 * (1 - b + b * (title_len / avg_title)) + tf_title)),
                                0
                            ) * 1.5
                        ) + (
                            if(tf_content > 0,
                                (log(1 + (N - stats.df_content + 0.5) / (stats.df_content + 0.5))) * (((k1 + 1) * tf_content) / (k1 * (1 - b + b * (content_len / avg_content)) + tf_content)),
                                0
                            ) * 1.0
                        )
                    ) AS base_score,
                    
                    -- 2. Count Unique Matches (Coordination)
                    uniq(matched_term) AS match_count,
            
                    -- 3. Apply Coordination Boost
                    -- If match_count is 1, multiplier is 1.1
                    -- If match_count is 2, multiplier is 1.2
                    -- This pushes multi-term matches to the top without removing single-term matches.
                    (base_score * (1 + (0.1 * match_count))) AS final_score

                FROM {index_name}

                -- 1. Explode matched terms
                ARRAY JOIN arrayIntersect(arrayConcat(title_tokens, content_tokens), query_tokens) AS matched_term

                -- 2. Join Global Stats
                INNER JOIN (
                    SELECT 
                        term, 
                        countIf(has(title_tokens, term)) as df_title,
                        countIf(has(content_tokens, term)) as df_content
                    FROM {index_name}
                    -- Use the array directly for optimization
                    ARRAY JOIN arrayIntersect(arrayDistinct(arrayConcat(title_tokens, content_tokens)), query_tokens) AS term
                    WHERE hasAny(title_tokens, query_tokens) OR hasAny(content_tokens, query_tokens)
                    GROUP BY term
                ) AS stats ON stats.term = matched_term

                -- 3. Calculate local TF
                WHERE 
                    (countEqual(title_tokens, matched_term) AS tf_title) >= 0
                    AND 
                    (countEqual(content_tokens, matched_term) AS tf_content) >= 0
                    AND (tf_title > 0 OR tf_content > 0)

                GROUP BY _id, title_len, content_len
                ORDER BY final_score DESC
                LIMIT {limit_k}
                """

        try:
            res = client.query(sql)
            hits = {}
            for row in res.result_rows:
                doc_id = row[0]
                score = row[1]
                hits[doc_id] = score
            results[query_id] = hits

        except Exception as e:
            # Print sql only if you need to debug deeply
            # print(sql)
            msg.fail(f"Query failed: {e} and query is {query_text}")
            continue

    # 5. Calculate Metrics
    if not results:
        msg.fail("No results returned. Check if index is empty or queries match nothing.")
        sys.exit(1)

    msg.info("Calculating Metrics...")
    evaluate_all(qrels, results, k_values)
if __name__ == "__main__":
    typer.run(evaluate)