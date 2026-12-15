This repo has scripts and steps for evaluation of Manticore Search (MS) over example datasets for Information Retrieval (IR).

We try to evaluate how MS compares with Elasticsearch (ES) and how both compare for retrieval using BM25.

We try to mimic ES settings for BM25 search as described [here](https://www.elastic.co/blog/practical-bm25-part-2-the-bm25-algorithm-and-its-variables).

The evaluation is done comparing various IR benchmarking metrics, implemented in [BEIR](https://github.com/UKPLab/beir).
BEIR is a python package for benchmarking models/algorithms for IR tasks.

All Results:
---
Look at all the results [here](./RESULTS.md).

Look at all the updated results [here](./RESULTS-UPDATED.md). Thanks to the manticore team for addressing the concerns we raised!

Look at all the updated results [here](./RESULTS-UPDATED-DEC2024.md). Latest version of manticore and dependencies as of Dec 2024.

Look at all the updated results [here](./RESULTS-UPDATED-23DEC2024.md). Latest version of manticore and dependencies as of 23 Dec 2024.

Setup for data:
---
We evaluate on the datasets below.

1. TREC-COVID https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/trec-covid.zip
2. NF-CORPUS https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip

Run the below commands in the directory you clone the repo:
```shell
cd data
wget https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/trec-covid.zip
wget https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip
tar -xvzf nfcorpus.zip
tar -xvzf trec-covid.zip
cd ..
```

NOTES: 

Meta information about the datasets:
1. Each dataset has two fields with contents that needs be indexed, a `title` and `txt` field.
2. The trec-covid dataset has `171332` documents while nfcorpus has `3633` documents.
3. For IR evaluation, each dataset has a fixed set of queries and corresponding relevant documents. 
4. The trec-covid dataset has `50` queries while nfcorpus has `323` queries. 

Setup for code:
---

1. Create and activate conda env:
```shell
conda create --name ir-bm25-benchmark python=3.10
conda activate ir-bm25-benchmark
```

2. Install dependencies:
```shell
pip install -r requirements.txt
pip install --no-deps -r requirements_no_deps.txt
```

The updated results required `manticoresearch-python` client version that was not available via pip as of this writing. To install the latest use:
```
pip install git+https://github.com/manticoresoftware/manticoresearch-python.git@master
```

Confirm using pip list that version installed is >=2.0.0
```
pip list | grep manticoresearch
manticoresearch   2.0.0
```

Evaluating Manticore Search:
---

1. For Pull docker image and start container 
```shell
docker pull manticoresearch/manticore
docker run -p 9306:9306 -p 9308:9308 manticoresearch/manticore
```
- For Manticore dev version (MS dev)
```shell
docker pull manticoresearch/manticore:dev
docker run -p 9306:9306 -p 9308:9308 manticoresearch/manticore:dev
```

2. Create and populate indices:

a. Create indices with default settings:
```shell
python -m benchmark.manticore.prepare data/trec-covid/corpus.jsonl trec_covid
python -m benchmark.manticore.prepare data/nfcorpus/corpus.jsonl nfcorpus
```

b. Create indices with settings to mimic ES-like BM25 behavior for search:
```shell
python -m benchmark.manticore.prepare data/trec-covid/corpus.jsonl trec_covid_es_like --index-es-like
python -m benchmark.manticore.prepare data/nfcorpus/corpus.jsonl nfcorpus_es_like --index-es-like
```

**NOTE 1:** 

The following options are set on the indices for the ES-like BM25 behaviour:
```shell
stopwords='en'
stopwords_unstemmed='1'
morphology='stem_en'
html_strip = '1'
index_exact_words = '1'
index_field_lengths = '1'
```

These options apply to the two text fields of the document collections. More details about indexing can be found in this [function](benchmark/manticore/prepare.py). 

**NOTE 2:**
The following MS ranking options are set for the evaluation of the ES-like BM25 behaviour:
```shell
ranker=expr('sum(10000 * bm25f(1.2,0.75,{{title=1,content=1}}))'), idf='plain,tfidf_unnormalized'
```

**NOTE 3:** 

Manticore's default english stops words is much longer than that for ElasticSearch.
For the `*es_like` indices you can set use the same stops words as ElasticSearch. 
But we've noticed that our evaluation performance is poor when we limit to ES only stop words.
For this, copy the file in `data/elasticsearch_en_stop_words` to your manticore docker container, say at location 
`/var/lib/manticore/data/`. 
You can then change your index preparation script to this:
```shell
python -m benchmark.manticore.prepare data/trec-covid/corpus.jsonl trec_covid_es_like --index-es-like --stop-words /var/lib/manticore/data/elasticsearch_en_stop_words
python -m benchmark.manticore.prepare data/nfcorpus/corpus.jsonl nfcorpus_es_like --index-es-like --stop-words /var/lib/manticore/data/elasticsearch_en_stop_words
```

**NOTE 4:**

Elasticsearch indices are built according to this function in [BEIR](https://github.com/UKPLab/beir/blob/a55552db70f37102352fd5c21b4e811516659a55/beir/retrieval/search/lexical/elastic_search.py#L68) where the two text fields are indexed with the ES English analyzer.
The resulting indices are then queried with a [multi-match](https://www.elastic.co/guide/en/elasticsearch/reference/current/query-dsl-multi-match-query.html) query over these two fields, as detailed in this [function](https://github.com/UKPLab/beir/blob/a55552db70f37102352fd5c21b4e811516659a55/beir/retrieval/search/lexical/elastic_search.py#L119).


Evaluate:

a. Evaluate retrieval for MS default settings:
```shell
python -m benchmark.manticore.evaluate data/nfcorpus test nfcorpus
python -m benchmark.manticore.evaluate data/trec-covid test trec_covid
```

b. Evaluate retrieval for MS with ES-like settings:
```shell
python -m benchmark.manticore.evaluate data/nfcorpus test nfcorpus_es_like
python -m benchmark.manticore.evaluate data/trec-covid test trec_covid_es_like
```

Evaluating SereneDB:
---

Scripts live in [benchmark/serenedb](benchmark/serenedb) and mirror the ClickHouse ones. SereneDB speaks the PostgreSQL
wire protocol, so they use `psycopg` (in `requirements.txt`).

1. Start SereneDB v26.12.1 (port 7890, user `postgres`, trust auth for local testing):
```shell
docker run -d --name serenedb -p 7890:7890 -e SERENEDB_HOST_AUTH_METHOD=trust -v serenedb-data:/var/lib/serenedb serenedb/serenedb:26.12.1
```

Activate the project venv first (`source .venv/bin/activate`); conda `base` lacks `beir`/ONNX deps.
Each script also accepts `--host`, `--port`, `--username`, `--password`.

2. BM25: one inverted index on `title` + `content` with a dictionary that lowercases, removes the Elasticsearch English
stop words (`benchmark/serenedb/data/elasticsearch_en_stop_words`) and applies the English stemmer. Scored with
`BM25(idx.tableoid, 1.2, 0.75)`; title boosted 1.5x like the ClickHouse SQL (`--title-boost`).
```shell
python -m benchmark.serenedb.prepare data/trec-covid/corpus.jsonl --table-name trec_covid --recreate
python -m benchmark.serenedb.prepare data/nfcorpus/corpus.jsonl --table-name nfcorpus --recreate
python -m benchmark.serenedb.evaluate --data-paths "data/trec-covid,data/nfcorpus" --splits test --table-names "trec_covid,nfcorpus"
```

Tuned BM25 (best on nfcorpus, see [RESULTS-SERENEDB.md](RESULTS-SERENEDB.md)), same table, title and content still
searched separately; only the title boost and k1 change:

```shell
python -m benchmark.serenedb.evaluate --data-paths data/nfcorpus --table-names nfcorpus --title-boost 0.5 --k1 2.0 --b 0.75
```

3. Embeddings (once per dataset, reusable by any engine): stella-400m, 1024 dims, document text = title + " " + text.
Saved to `data/<dataset>/stella_400m_embeddings.npy` (row i = line i of `corpus.jsonl`, git-ignored). Batched,
length-sorted (batch size 16), resumable (re-run the same command). `--device auto` (default) uses the Mac GPU
(PyTorch MPS, ~0.3 s/doc on an M4 Pro vs ~1.3 s/doc for ONNX on CPU), CUDA if present, else ONNX on CPU (`--device cpu`).
All devices give the same vectors (cosine 1.0, 512-token truncation).
```shell
python -m benchmark.serenedb.embed data/nfcorpus/corpus.jsonl
python -m benchmark.serenedb.embed data/trec-covid/corpus.jsonl
```

4. Vector and hybrid tables: same BM25 index plus an HNSW cosine index on `vector`, loaded from the saved embeddings.
```shell
python -m benchmark.serenedb.prepare_hybrid data/nfcorpus/corpus.jsonl --table-name nfcorpus_hybrid --recreate --embeddings-file data/nfcorpus/stella_400m_embeddings.npy
python -m benchmark.serenedb.prepare_hybrid data/trec-covid/corpus.jsonl --table-name trec_covid_hybrid --recreate --embeddings-file data/trec-covid/stella_400m_embeddings.npy
```

5. Evaluate (comma-separated datasets give a combined NDCG table; per-query metrics go to `benchmark_serenedb_*.csv`):
- `evaluate_vector`: kNN cosine only.
- `evaluate_hybrid`: weighted fusion as in the [SereneDB hybrid search docs](https://serenedb.com/docs/search/hybrid-search):
  (1 - `alpha`) * min-max(BM25) + `alpha` * min-max(vector), 100 candidates per branch.
  `--norm max --window 2000` reproduces the ClickHouse hybrid (BM25 / max BM25 + cosine similarity).
- `evaluate_hybrid_rrf`: RRF as in the SereneDB docs: `RANK()` per branch, sum of 1 / (60 + rank), 100 per branch.
  `--rrf-k 30 --fts-weight 3 --window 2000` reproduces the ClickHouse RRF.

Results: [RESULTS-SERENEDB.md](./RESULTS-SERENEDB.md).
```shell
python -m benchmark.serenedb.evaluate_vector --data-paths "data/trec-covid,data/nfcorpus" --splits test --table-names "trec_covid_hybrid,nfcorpus_hybrid"
python -m benchmark.serenedb.evaluate_hybrid --data-paths "data/trec-covid,data/nfcorpus" --splits test --table-names "trec_covid_hybrid,nfcorpus_hybrid" --alpha 0.5
python -m benchmark.serenedb.evaluate_hybrid_rrf --data-paths "data/trec-covid,data/nfcorpus" --splits test --table-names "trec_covid_hybrid,nfcorpus_hybrid"
```
Queries are embedded like the ClickHouse scripts (stella DOCUMENT, no instruction); `--query-prompt` uses stella's
query instruction instead. `--ef-search` sets `sdb_hnsw_ef_search`.

Cross-engine vector / hybrid comparison (SereneDB, Manticore, ClickHouse):
---

[benchmark/hybrid_compare](benchmark/hybrid_compare) queries all three engines with the same cached query vectors.
Each engine's text branch is its own BM25 setup. RRF uses the same formula everywhere (k=60, equal weights, 100 per
branch; native `OPTION fusion_method='rrf'` on Manticore). Results are in [RESULTS-SERENEDB.md](RESULTS-SERENEDB.md).

Load the hybrid tables from the saved embeddings (no re-embedding):
```shell
python -m benchmark.serenedb.prepare_hybrid data/trec-covid/corpus.jsonl --table-name trec_covid_hybrid --recreate --embeddings-file data/trec-covid/stella_400m_embeddings.npy
python -m benchmark.manticore.prepare_hybrid_npy data/trec-covid/corpus.jsonl trec_covid_hybrid --embeddings-file data/trec-covid/stella_400m_embeddings.npy --recreate
python -m benchmark.clickhouse.prepare_hybrid_npy data/trec-covid/corpus.jsonl --table-name trec_covid_hybrid --embeddings-file data/trec-covid/stella_400m_embeddings.npy --recreate
```

Evaluate (`--mode vector|rrf|weighted`, `--query-prompt/--no-query-prompt`, `--rounds`, `--alpha`, `--ef`, RRF weights `--vec-weight` / `--fts-weight`), then
compare runs saved from different loads with each other and with the exact top-k:
```shell
python -m benchmark.hybrid_compare.exact data/trec-covid --query-prompt --out runs/trec-covid_exact_prompt.json
python -m benchmark.hybrid_compare.evaluate --engine manticore --mode rrf --data-path data/trec-covid --table trec_covid_hybrid --query-prompt --rounds 3 --out runs/mc_rrf_load1.json
python -m benchmark.hybrid_compare.stability runs/mc_vector_load1.json runs/mc_vector_load2.json runs/mc_vector_load3.json --exact runs/trec-covid_exact_prompt.json
```

Evaluating Elasticsearch:
---

1. Run ElasticSearch in a docker container:
```shell
docker pull elasticsearch:7.17.0
docker-compose up
```

Wait for a couple of minutes for the docker container to be ready.

2. Evaluate: (This re-creates an index each time you evaluate)
```shell
python -m benchmark.es.evaluate_bm25 data/trec-covid test trec_covid
python -m benchmark.es.evaluate_bm25 data/nfcorpus test nfcorpus
```

Note: There is a sleep of 10 seconds between the creation of the index and the evaluation in the above script. 
This allows ES to finish the indexing before we run the evaluations.

Findings:
---

We are looking to compare all the different strategies we used for indexing and search using the metric `NDCG@10`.
This is metric reported by the BEIR paper and can be accessed [here](https://docs.google.com/spreadsheets/d/1L8aACyPaXrL8iEelJLGqlMqXKPX2oSP_R10pZoy77Ns/edit?usp=sharing) for these two datasets and others.
Other metrics printed below are simply for sanity checks.

Comments: (In context of Manticore 4.2.0. Concerns raised were fixed in 4.2.1. See updated results [here](./RESULTS-UPDATED.md))

1. Comparing to the results for `NDCG@10` achieved with MS using ES-like settings:
   3. **For the trec-covid dataset: `NDCG@10` jumps to `0.59764`, but we still fall short of the best of `0.68803` reported with ES.**
   4. **For the nfcorpus dataset: `NDCG@10` jumps to `0.31715`, but we still fall short of the best of `0.34281` reported with ES.**
2. Comparing to the results for `NDCG@10` achieved with ES:
   1. MS performs very poorly for the trec-covid dataset - `0.29494` compared to the `0.68803` for ES.
   2. MS performs slightly poor for the nfcorpus dataset - `0.28791` compared to the `0.34281` for ES.
3. Comparing to the results for `NDCG@10` reported by BEIR against ES:
   1. These numbers should match exactly, but they are actually better in reality.
   2. The reported benchmark had a bug concerning reproducibility. More details [here](https://github.com/UKPLab/beir/issues/58).

Results for trec-covid:

|        dataset | settings              |     NDCG@10 |
|---------------:|:----------------------|------------:|
|     trec-covid | MS (default)          |     0.29494 |
| **trec-covid** | **MS (es-like)**      | **0.59764** |
| **trec-covid** | **MS dev (es-like)**         | **0.71211** |
| **trec-covid** | **ES**                | **0.68803** |
|     trec-covid | ES (reported in BEIR) |       0.616 |

Results for nfcorpus:

|    dataset | settings              | NDCG@10 |
|-----------:|:----------------------|--------:|
|   nfcorpus | MS (default)          | 0.28791 |
|   **nfcorpus** | **MS (es-like)**          | **0.31715** |
|   **nfcorpus** | **MS dev (es-like)**          | **0.34537** |
|   **nfcorpus** | **ES**                    | **0.34281** |
|   nfcorpus | ES (reported in BEIR) |   0.297 |

Versions:
---
Elasticsearch version: 7.17.0

Run using [this](https://hub.docker.com/layers/elasticsearch/library/elasticsearch/7.17.0/images/sha256-fa7141154a7e14df214e42f08c333702403eb88c02ba44e79322a1f42d733013?context=explore) docker image.

Manticore Search version: Manticore 4.2.0 15e927b28@211223 release

Run using [this](https://hub.docker.com/layers/manticoresearch/manticore/4.2.0/images/sha256-b49a09d569838908bd9759d99eaf2807a2f851aadfeff422cf754addbb4bc3ac?context=explore) docker image.

Manticore Search version (with fixes): Manticore 4.2.1 d039fba84@220407 release

Run using [this](https://hub.docker.com/layers/manticoresearch/manticore/4.2.0/images/sha256-b49a09d569838908bd9759d99eaf2807a2f851aadfeff422cf754addbb4bc3ac?context=explore) docker image.

Manticore Search version (Dec 2024): Manticore 6.3.8

Run using [this](https://hub.docker.com/layers/manticoresearch/manticore/latest/images/sha256-b86e0dc6529f48205896ba6e90720bcb0814ab5a3d319b4964b31a56b7fedc06) docker image + Updates to manticoresearch python version to 4.0.0 and beir version to 2.0.0
