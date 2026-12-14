import json
import re
import sys
import time
from itertools import islice

import clickhouse_connect
import nltk
import typer
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer
from wasabi import msg

from benchmark.search import Vectorizer, TextType
from benchmark.search.vectorizers import get_vectorizer

# Ensure NLTK resources are downloaded (Run once)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    print("Downloading NLTK data...")
    nltk.download('punkt', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('omw-1.4', quiet=True)

# Initialize NLP Tools
lemmatizer = WordNetLemmatizer()
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))


# --- 2. The NLP Processor (Matches your Query Logic) ---
def process_text(text):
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

    return processed, len(processed)

def get_vectors(text:str):
    vectorizer: Vectorizer = get_vectorizer("stella-400m-onnx")
    vec = vectorizer.encode(text, text_type=TextType.DOCUMENT)
    return vec


def take(n, iterable):
    return list(islice(iterable, n))


def read_data(data_file: str):
    with open(data_file) as corpus_file:
        corpus = corpus_file.readlines()
        for example in corpus:
            data = json.loads(example)
            yield data


def prepare(
        data_file: str,
        table_name: str = "nfcorpus_hybrid",
        database: str = "lis",
        create_table: bool = True,
        insert_batch_size: int = 10,  # ClickHouse likes larger batches
        host: str = "research-02.dmetrics.internal",
        port: int = 18123,
        username: str = "default",
        password: str = "default"
):
    """
    Reads JSONL data, processes NLP tokens, and inserts into ClickHouse.
    """

    # 1. Connect to ClickHouse
    try:
        client = clickhouse_connect.get_client(
            host=host, port=port, username=username, password=password, database=database,connect_timeout=600,compress=True
        )
        msg.good(f"Connected to ClickHouse at {host}:{port}")
    except Exception as e:
        msg.fail(f"Connection failed: {e}")
        sys.exit(1)

    # 2. Create Table (If requested)
    if create_table:
        # I adjusted your SQL slightly to fix the ORDER BY mismatch
        # and ensure types are correct for standard ClickHouse.
        ddl = f"""
        CREATE TABLE IF NOT EXISTS {database}.{table_name}
        (
            _id String,
            title String,
            content String CODEC(ZSTD(3)),
            url String,
            
            title_clean String MATERIALIZED  lower(replaceRegexpAll(title, '[^a-zA-Z0-9\\s]', '')),
            content_clean String MATERIALIZED lower(replaceRegexpAll(title, '[^a-zA-Z0-9\\s]', '')),

            -- Full-text Processed Tokens (Computed in Python)
            title_tokens Array(String),
            content_tokens Array(String),

            -- Pre-calculated Lengths (for BM25)
            title_len UInt32,
            content_len UInt32,
            vector Array(Float32) CODEC(NONE),

            -- FTS Indexes
            INDEX idx_title (title_clean) TYPE text(tokenizer = splitByNonAlpha),
            INDEX idx_content (content_clean) TYPE text(tokenizer = splitByNonAlpha),
            
            INDEX chunk_vec_idx vector TYPE vector_similarity('hnsw','cosineDistance',1024) GRANULARITY 100000000,
            CONSTRAINT check_vector_len CHECK length(vector) = 1024
        )
        ENGINE = MergeTree()
        ORDER BY _id
        SETTINGS index_granularity = 8192;
        """
        try:
            client.command(ddl)
            msg.info(f"Ensured table {table_name} exists.")
        except Exception as e:
            msg.fail(f"Failed to create table: {e}")
            sys.exit(1)

    # 3. Process and Insert Data
    start_time = time.time()
    total_inserted = 0

    # Create a generator for our data
    data_generator = read_data(data_file)

    while True:
        # Grab a batch of raw docs
        batch_raw = take(insert_batch_size, data_generator)
        if not batch_raw:
            break

        batch_rows = []

        # CPU INTENSIVE PART: NLP Processing
        # (This is why we optimized process_text!)
        for doc in batch_raw:
            # Extract fields
            doc_id = doc.get("_id", "")
            title:str = doc.get("title", "")
            content:str = doc.get("text", "")  # Manticore script used 'text', mapping to 'content'
            url = doc.get("metadata", {}).get("url", "")

            # Run NLP
            t_tokens, t_len = process_text(title)
            c_tokens, c_len = process_text(content)
            vector = get_vectors(title + " " + content)

            # Create Row Tuple matching the CREATE TABLE order
            batch_rows.append((
                doc_id,
                title,
                content,
                url,
                t_tokens,
                c_tokens,
                t_len,
                c_len,
                vector
            ))

        # Insert into ClickHouse
        try:
            client.insert(
                table_name,
                batch_rows,
                column_names=[
                    '_id', 'title', 'content', 'url',
                    'title_tokens', 'content_tokens',
                    'title_len', 'content_len','vector'
                ]
            )
            total_inserted += len(batch_rows)
            print(f"Inserted batch: {len(batch_rows)} rows. Total: {total_inserted}")
        except Exception as e:
            msg.fail(f"Failed to insert batch: {e}")
            # Optional: continue or break
            break

    elapsed = time.time() - start_time
    msg.good(f"Finished! Inserted {total_inserted} documents in {elapsed:.2f}s")


if __name__ == "__main__":
    typer.run(prepare)
