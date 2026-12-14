import re
import sys
from typing import List

import clickhouse_connect
import typer
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer
from beir.datasets.data_loader import GenericDataLoader
from benchmark.utils.eval import evaluate_all
from tqdm import tqdm
from wasabi import msg
from sentence_transformers import SentenceTransformer

# --- 1. NLP SETUP ---
try:
    stop_words = set(stopwords.words('english'))
except LookupError:
    nltk.download('stopwords')
    nltk.download('wordnet')
    stop_words = set(stopwords.words('english'))

lemmatizer = WordNetLemmatizer()
stemmer = PorterStemmer()


def process_query(text: str) -> List[str]:
    """
     Tokenizes, removes special chars, removes stop words, lemmatizes, and stems.
    """
    if not text:
        return []

    # Clean special chars but keep spaces
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)

    words = nltk.word_tokenize(text.lower())
    processed = []
    for word in words:
        if word.isalnum() and word not in stop_words:
            lemma = lemmatizer.lemmatize(word)
            stem = stemmer.stem(lemma)
            processed.append(stem)

    return processed


# --- 2. CLICKHOUSE STATS FETCHER ---
def get_index_stats(client, table_name):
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
        index_name: str = "lis.trec_covid_latest",
        vector_col: str = "vector",  # Name of your embedding column in ClickHouse
        model_name: str = "msmarco-distilbert-base-v4",  # Model used for your doc embeddings
        k_values: List[int] = [1, 2, 5, 10],
        host: str = "research-02.dmetrics.internal",
        port: int = 18123,
        username: str = "default",
        password: str = "default",
        alpha: float = 0.5  # Weight for Vector Search (0.0 = Pure Text, 1.0 = Pure Vector)
):
    # 1. Load Data
    msg.info(f"Loading BEIR data from {data_path}...")
    corpus, queries, qrels = GenericDataLoader(data_folder=data_path).load(split=split)

    # 2. Load Embedding Model
    msg.info(f"Loading Embedding Model: {model_name}...")
    model = SentenceTransformer(model_name)

    # 3. Connect to ClickHouse
    try:
        client = clickhouse_connect.get_client(
            host=host, port=port, username=username, password=password,
            connect_timeout=600, compress=True
        )
        client.query("SET max_execution_time = 60")
        msg.good("Connected to ClickHouse")
    except Exception as e:
        msg.fail(f"Connection failed: {e}")
        sys.exit(1)

    # 4. Get Global Stats
    stats = get_index_stats(client, index_name)
    msg.info(f"Stats: N={int(stats['N'])}, AvgTitle={stats['avg_title']:.1f}")

    results = dict()

    # BM25 Parameters
    k1 = 1.2
    b = 0.75

    # Hybrid Weights
    w_vec = alpha
    w_fts = 1.0 - alpha

    msg.info(f"Starting Hybrid Search (Alpha={alpha})...")

    for query_id, query_text in tqdm(queries.items()):

        # A. Prepare Keyword Tokens
        q_tokens = process_query(query_text)
        if not q_tokens:
            continue
        q_tokens_sql = "[" + ",".join([f"'{t}'" for t in q_tokens]) + "]"

        # B. Prepare Query Vector
        # Encode and convert to string format for SQL: [0.1, -0.2, ...]
        q_vec_numpy = model.encode(query_text)
        q_vec_sql = "[" + ",".join(map(str, q_vec_numpy.tolist())) + "]"

        limit_k = 1000

        # --- HYBRID SQL QUERY ---
        sql = f"""
        WITH 
            {q_tokens_sql} AS query_tokens,
            {q_vec_sql} AS query_vector,
            {stats['N']} AS N,
            {k1} AS k1,
            {b} AS b,
            {stats['avg_title']} AS avg_title,
            {stats['avg_content']} AS avg_content,
            {w_fts} AS w_fts,
            {w_vec} AS w_vec

        /* CTE 1: Text Search Candidates (Weighted BM25) */
        SELECT 
            doc_id,
            -- Normalized Fusion: (BM25 / MaxBM25 * w_fts) + (Vector * w_vec)
            (
                (ifNull(fts_score, 0) / ifNull(max_fts, 1)) * w_fts 
                + 
                ifNull(vec_score, 0) * w_vec
            ) AS final_score
        FROM (
            SELECT
                _id AS doc_id,

                -- TEXT SCORE (BM25)
                sum(
                    if(tf_title > 0,
                        (log(1 + (N - stats.df_title + 0.5) / (stats.df_title + 0.5))) * (((k1 + 1) * tf_title) / (k1 * (1 - b + b * (title_len / avg_title)) + tf_title)),
                        0
                    ) * 1.5 
                    + 
                    if(tf_content > 0,
                        (log(1 + (N - stats.df_content + 0.5) / (stats.df_content + 0.5))) * (((k1 + 1) * tf_content) / (k1 * (1 - b + b * (content_len / avg_content)) + tf_content)),
                        0
                    ) * 1.0
                ) AS fts_score,

                -- VECTOR SCORE (Cosine Similarity: 1 - Distance)
                -- Max ensures we handle 1-to-1 or 1-to-many relationship gracefully
                max(1 - cosineDistance({vector_col}, query_vector)) AS vec_score

            FROM {index_name}

            -- 1. Explode Text Matches
            -- Note: For Hybrid, we technically shouldn't restrict to *only* text matches if we want full recall,
            -- but for performance on large datasets without a Vector Index, this is a common optimization (Rescoring).
            -- If you have a vector index, remove this ARRAY JOIN and use the index in PREWHERE.
            ARRAY JOIN arrayIntersect(arrayConcat(title_tokens, content_tokens), query_tokens) AS matched_term

            -- 2. Join Global Stats
            INNER JOIN (
                SELECT 
                    term, 
                    countIf(has(title_tokens, term)) as df_title,
                    countIf(has(content_tokens, term)) as df_content
                FROM {index_name}
                ARRAY JOIN arrayIntersect(arrayDistinct(arrayConcat(title_tokens, content_tokens)), query_tokens) AS term
                WHERE hasAny(title_tokens, query_tokens) OR hasAny(content_tokens, query_tokens)
                GROUP BY term
            ) AS stats ON stats.term = matched_term

            -- 3. Calculate TF
            WHERE (countEqual(title_tokens, matched_term) AS tf_title) >= 0
              AND (countEqual(content_tokens, matched_term) AS tf_content) >= 0
              AND (tf_title > 0 OR tf_content > 0)

            GROUP BY doc_id, title_len, content_len
        ) 
        -- Calculate Max BM25 Score for Normalization on the fly
        CROSS JOIN (
            SELECT max(base_score) as max_fts 
            FROM (
                 SELECT sum(
                    if(tf_title > 0, (log(1+(N-df_title+0.5)/(df_title+0.5)))*(((k1+1)*tf_title)/(k1*(1-b+b*(title_len/avg_title))+tf_title)), 0)*1.5 +
                    if(tf_content > 0, (log(1+(N-df_content+0.5)/(df_content+0.5)))*(((k1+1)*tf_content)/(k1*(1-b+b*(content_len/avg_content))+tf_content)), 0)*1.0
                 ) as base_score
                 FROM {index_name}
                 ARRAY JOIN arrayIntersect(arrayConcat(title_tokens, content_tokens), query_tokens) AS matched_term
                 INNER JOIN (
                    SELECT term, countIf(has(title_tokens,term)) as df_title, countIf(has(content_tokens,term)) as df_content
                    FROM {index_name}
                    ARRAY JOIN arrayIntersect(arrayDistinct(arrayConcat(title_tokens, content_tokens)), query_tokens) AS term
                    WHERE hasAny(title_tokens, query_tokens) OR hasAny(content_tokens, query_tokens) GROUP BY term
                 ) AS stats ON stats.term = matched_term
                 WHERE (countEqual(title_tokens, matched_term) > 0 OR countEqual(content_tokens, matched_term) > 0)
                 GROUP BY _id, title_len, content_len
                 ORDER BY base_score DESC LIMIT 1
            )
        ) AS normalization

        ORDER BY final_score DESC
        LIMIT {limit_k}
        """

        try:
            res = client.query(sql)
            hits = {}
            for row in res.result_rows:
                # ClickHouse returns tuples, doc_id is index 0, score is index 1
                doc_id = row[0]
                score = row[1]
                hits[doc_id] = score
            results[query_id] = hits

        except Exception as e:
            msg.fail(f"Query failed: {e}")
            continue

    # 5. Metrics
    if not results:
        msg.fail("No results returned.")
        sys.exit(1)

    msg.info("Calculating Metrics...")
    evaluate_all(qrels, results, k_values)


if __name__ == "__main__":
    typer.run(evaluate)