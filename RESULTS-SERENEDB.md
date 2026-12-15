Below are results with:

SereneDB v26.12.1 (`serenedb/serenedb:26.12.1`, local Docker on an Apple M4 Pro). Scripts: [benchmark/serenedb](benchmark/serenedb), setup in the README.

- BM25: SereneDB inverted index on `title` + `content` (lowercase, Elasticsearch English stop words, English stemmer),
  `BM25(idx.tableoid, 1.2, 0.75)`, `title @@ q OR content @@ q` with title boost 1.5.
- Vector: stella-400m (1024 dims) document embeddings from `benchmark.serenedb.embed`, HNSW cosine index in the same
  inverted index, query embedded with the same model.
- Hybrid: the patterns from https://serenedb.com/docs/search/hybrid-search (100 candidates per branch, UNION ALL,
  GROUP BY id). The ClickHouse-style settings are kept for comparison.
- Query time is the average SereneDB round trip per query (excludes query embedding).

The SereneDB hybrid (RRF) setting for both datasets, compared with Manticore and ClickHouse, is summarised in [SERENEDB-BENCHMARKING.md](SERENEDB-BENCHMARKING.md).

trec-covid results are in [their own section](#trec-covid-171332-docs-50-queries) below. The three-engine vector/hybrid comparison (SereneDB, Manticore, ClickHouse) is in [its own section](#vector-and-hybrid-serenedb-vs-manticore-3213-vs-clickhouse-2611).

Summary for nfcorpus (323 queries):

| method | settings | NDCG@1 | NDCG@10 | Recall@10 | avg query time |
|:--|:--|--:|--:|--:|--:|
| BM25 | title boost 1.5 | 0.43808 | 0.31881 | 0.15405 | 0.8 ms |
| BM25 tuned | title ^0.5 OR content, k1 2.0, b 0.75 (see below) | 0.42879 | 0.33083 | 0.15978 | 0.7 ms |
| Vector | HNSW cosine, top 2000 | **0.52012** | **0.41242** | **0.20771** | 12.0 ms |
| Hybrid weighted (docs) | alpha 0.5, min-max per branch, 100 per branch | 0.47988 | 0.40052 | 0.20348 | 7.1 ms |
| Hybrid RRF (docs) | k=60, equal weights, 100 per branch | 0.47523 | 0.38723 | 0.19553 | 6.8 ms |
| Hybrid weighted (ClickHouse-style) | alpha 0.5, BM25/max + cosine, 2000 per branch | 0.44427 | 0.36691 | 0.18993 | 15.0 ms |
| Hybrid RRF (ClickHouse-style) | k=30, BM25 x3, 2000 per branch | 0.46285 | 0.36656 | 0.18640 | 14.5 ms |

## BM25: tuned SereneDB vs Manticore 32.1.3 vs ClickHouse 26.11 (nfcorpus)

All three engines run in local Docker on the same machine (Apple M4 Pro), back to back, three rounds each (the
numbers were identical across rounds; times varied by <10%). Every engine returns the top 2000 hits per query, and
all 323 queries are scored (a query with no hits counts as 0).

| engine | setup | NDCG@1 | NDCG@5 | NDCG@10 | avg query time |
|:--|:--|--:|--:|--:|--:|
| SereneDB 26.12.1 | **tuned**: title ^0.5 OR content, ES stop words, k1 2.0, b 0.75 | 0.42879 | 0.36269 | **0.33083** | **0.7 ms** |
| Manticore 32.1.3 | `nfcorpus_es_like1` (row-wise, stem_en, `stopwords='en'`, bm25f 1.2/0.75) | 0.43189 | 0.36543 | 0.32933 | 1.7 ms |
| SereneDB 26.12.1 | baseline (ClickHouse query shape): title ^1.5 OR content, ES stop words, k1 1.2, b 0.75 | **0.43808** | 0.35202 | 0.31881 | 0.7 ms |
| ClickHouse 26.11 | term-postings BM25 (`benachmarking-ch` evaluate.py), title x1.5 | 0.42415 | 0.33511 | 0.30259 | 5.0 ms |

Recall@10: SereneDB tuned 0.15978, Manticore 0.15627, SereneDB baseline 0.15405 (the ClickHouse script prints
NDCG only for this run).

Why the older Manticore number (0.34537) looks higher: `benchmark/manticore/evaluate.py` drops queries that return no
hits before averaging. 15 nfcorpus queries match no document in any engine (`amnesia`, `okra`, `Zoloft`, `Yale`, …),
so Manticore was averaged over 308 queries while ClickHouse and SereneDB use all 323. Manticore 32.1.3 reproduces
0.34537 with the old behaviour; `--no-drop-empty` (new flag) gives 0.32933. On the same 308-query basis tuned SereneDB
is 0.3469.

Notes:
- Query time is the client round trip as measured by each script (psycopg for SereneDB, the Manticore HTTP client,
  clickhouse-connect over HTTP), so it includes some client overhead. ClickHouse query tokenisation (NLTK) happens
  before the timer.
- SereneDB WAND pruning applies only when the query's b matches the table's `optimize_top_k` (`bm25(1.2, 0.75)` by
  default). The tuned settings keep b = 0.75, so they use the same `nfcorpus` table as the baseline.
- The ClickHouse BM25 needs `term_postings_nfcorpus` and `dict_bm25_idf_nfcorpus`, which are not created by any script.
  They were rebuilt from the loaded table (this reproduces the earlier ClickHouse result 0.30259 exactly):

```sql
CREATE TABLE lis.term_postings_nfcorpus (term String, doc_id String, tf_title UInt32, tf_content UInt32,
    len_title UInt32, len_content UInt32) ENGINE = MergeTree ORDER BY (term, doc_id);
INSERT INTO lis.term_postings_nfcorpus SELECT term, _id, countEqual(title_tokens, term), countEqual(content_tokens, term),
    title_len, content_len FROM lis.nfcorpus ARRAY JOIN arrayDistinct(arrayConcat(title_tokens, content_tokens)) AS term;
CREATE TABLE lis.bm25_idf_nfcorpus (term String, idf_title Float64, idf_content Float64) ENGINE = MergeTree ORDER BY term;
INSERT INTO lis.bm25_idf_nfcorpus WITH (SELECT count() FROM lis.nfcorpus) AS N
    SELECT term, log(1 + (N - countIf(tf_title > 0) + 0.5) / (countIf(tf_title > 0) + 0.5)),
                 log(1 + (N - countIf(tf_content > 0) + 0.5) / (countIf(tf_content > 0) + 0.5))
    FROM lis.term_postings_nfcorpus GROUP BY term;
CREATE DICTIONARY lis.dict_bm25_idf_nfcorpus (term String, idf_title Float64, idf_content Float64) PRIMARY KEY term
    SOURCE(CLICKHOUSE(TABLE 'bm25_idf_nfcorpus' DB 'lis' USER 'default' PASSWORD 'default'))
    LIFETIME(0) LAYOUT(COMPLEX_KEY_HASHED());
```

### SereneDB BM25 tuning (nfcorpus, NDCG@10 over 323 queries)

Title and content stay separate fields, scored with SereneDB's `BM25()` and summed. Only SereneDB settings were tuned:
BM25 k1 and b, the `^` boost on the title clause, the `::merge` policy, and the text-search dictionary stages.
The stop-word list stays the benchmark's ES list (same file as the ClickHouse data).

| variant | NDCG@10 |
|:--|--:|
| baseline: title ^1.5 OR content, k1 1.2, b 0.75 | 0.31881 |
| title ^1.0 | 0.32426 |
| title ^0.5 | 0.32962 |
| **chosen: title ^0.5, k1 2.0, b 0.75** | **0.33083** |
| best seen in the grid (title ^0.6, k1 2.0, b 0.5) | 0.33092 |

Grid: k1 0.9–2.5 x b 0.3–0.9 x title boost 0.2–1.5 x merge sum/max. Title boost is what matters. Everything with
boost 0.4–0.6 and k1 1.5–2.5 lands at 0.328–0.331, so the choice keeps b at the default 0.75 (no table change needed).

Also tried, none better:
- `::merge('max')` instead of summing the two fields: best 0.326.
- Dictionary stages (baseline query): `strip_html()` 0.31886, `normalize_tokens(accent := false)` 0.31881,
  `filter_tokens(min_length := 2)` 0.31502, all three together 0.31508, no stop words 0.31671.
- Other scorers (TFIDF, lm_dirichlet, lm_jm, dfi) were 0.005–0.02 below BM25 in an earlier run.

For reference only (not a SereneDB setting): Manticore's 174-word English stop list in the dictionary instead of the ES
list adds about +0.002 (0.33321 with title ^0.5, k1 1.5, b 0.5).

These settings were picked on nfcorpus; check them on trec-covid before treating them as general.

Commands:

```shell
python -m benchmark.serenedb.prepare data/nfcorpus/corpus.jsonl --table-name nfcorpus --recreate
python -m benchmark.serenedb.evaluate --data-paths data/nfcorpus --table-names nfcorpus --title-boost 0.5 --k1 2.0 --b 0.75
python -m benchmark.manticore.prepare data/nfcorpus/corpus.jsonl nfcorpus_es_like1 --index-es-like
python -m benchmark.manticore.evaluate data/nfcorpus test nfcorpus_es_like1 --limit-k 2000 --no-drop-empty
# ClickHouse (from benachmarking-ch, after the SQL above):
python -m benchmark.clickhouse.prepare data/nfcorpus/corpus.jsonl --table-name nfcorpus --database lis --host localhost --port 8123
python -m benchmark.clickhouse.evaluate --data-paths data/nfcorpus --splits test --table-names nfcorpus --database lis --host localhost --port 8123
```

Alpha sweep for the docs weighted hybrid on nfcorpus (alpha = vector weight; min-max per branch, 100 per branch,
`--alpha <a>`):

| alpha | NDCG@1 | NDCG@10 | Recall@10 |
|--:|--:|--:|--:|
| 0.1 | 0.43963 | 0.34935 | 0.18273 |
| 0.2 | 0.44118 | 0.36110 | 0.18602 |
| 0.3 | 0.46440 | 0.37600 | 0.19254 |
| 0.4 | 0.47678 | 0.38907 | 0.19962 |
| 0.5 | 0.47988 | 0.40052 | 0.20348 |
| 0.6 | 0.48452 | 0.40604 | 0.20473 |
| 0.7 | 0.50155 | 0.41042 | 0.20570 |
| 0.8 | 0.51084 | 0.41415 | 0.20741 |
| 0.9 | 0.51238 | **0.41481** | 0.20725 |
| vector only | 0.52012 | 0.41242 | 0.20771 |

NDCG@10 rises steadily with the vector weight. alpha 0.8–0.9 is only slightly above vector alone (+0.002), so on
nfcorpus BM25 adds very little.

Results with all metrics:

1. BM25

```shell
python -m benchmark.serenedb.evaluate --data-paths data/nfcorpus --splits test --table-names nfcorpus
```

|    | metric   |     k=1 |     k=2 |     k=5 |    k=10 |
|---:|:---------|--------:|--------:|--------:|--------:|
|  0 | NDCG     | 0.43808 | 0.3964  | 0.35202 | 0.31881 |
|  1 | MAP      | 0.05715 | 0.08062 | 0.1054  | 0.12036 |
|  2 | Recall   | 0.05715 | 0.08571 | 0.12544 | 0.15405 |
|  3 | P        | 0.4582  | 0.38545 | 0.29907 | 0.22755 |
|  4 | MRR      | 0.4613  | 0.5     | 0.52446 | 0.53157 |
|  5 | R_cap    | 0.4613  | 0.39628 | 0.33782 | 0.29285 |
|  6 | Hole     | 0.05882 | 0.07895 | 0.08297 | 0.08793 |
|  7 | Accuracy | 0.4613  | 0.5387  | 0.62848 | 0.68421 |

2. Vector

```shell
python -m benchmark.serenedb.evaluate_vector --data-paths data/nfcorpus --splits test --table-names nfcorpus_hybrid
```

|    | metric   |     k=1 |     k=2 |     k=5 |    k=10 |
|---:|:---------|--------:|--------:|--------:|--------:|
|  0 | NDCG     | 0.52012 | 0.48386 | 0.44234 | 0.41242 |
|  1 | MAP      | 0.07011 | 0.0991  | 0.13286 | 0.15781 |
|  2 | Recall   | 0.07011 | 0.108   | 0.15955 | 0.20771 |
|  3 | P        | 0.5418  | 0.47214 | 0.37833 | 0.30619 |
|  4 | MRR      | 0.54489 | 0.59133 | 0.61847 | 0.62837 |
|  5 | R_cap    | 0.54489 | 0.48916 | 0.43055 | 0.39166 |
|  6 | Hole     | 0.04954 | 0.05418 | 0.07988 | 0.09536 |
|  7 | Accuracy | 0.54489 | 0.63777 | 0.73065 | 0.80186 |

3. Hybrid weighted, SereneDB docs (min-max per branch, alpha 0.5, 100 per branch)

```shell
python -m benchmark.serenedb.evaluate_hybrid --data-paths data/nfcorpus --splits test --table-names nfcorpus_hybrid
```

|    | metric   |     k=1 |     k=2 |     k=5 |    k=10 |
|---:|:---------|--------:|--------:|--------:|--------:|
|  0 | NDCG     | 0.47988 | 0.46693 | 0.43124 | 0.40052 |
|  1 | MAP      | 0.07205 | 0.10114 | 0.13358 | 0.15642 |
|  2 | Recall   | 0.07205 | 0.10686 | 0.15778 | 0.20348 |
|  3 | P        | 0.49536 | 0.4644  | 0.37461 | 0.29628 |
|  4 | MRR      | 0.50155 | 0.56811 | 0.59649 | 0.6057  |
|  5 | R_cap    | 0.50155 | 0.47678 | 0.42549 | 0.38042 |
|  6 | Hole     | 0.06192 | 0.06192 | 0.08421 | 0.10062 |
|  7 | Accuracy | 0.50155 | 0.63467 | 0.73375 | 0.80186 |

4. Hybrid RRF, SereneDB docs (k=60, equal weights, 100 per branch)

```shell
python -m benchmark.serenedb.evaluate_hybrid_rrf --data-paths data/nfcorpus --splits test --table-names nfcorpus_hybrid
```

|    | metric   |     k=1 |     k=2 |     k=5 |    k=10 |
|---:|:---------|--------:|--------:|--------:|--------:|
|  0 | NDCG     | 0.47523 | 0.46026 | 0.42072 | 0.38723 |
|  1 | MAP      | 0.07039 | 0.10044 | 0.13227 | 0.15395 |
|  2 | Recall   | 0.07039 | 0.10632 | 0.15536 | 0.19553 |
|  3 | P        | 0.49226 | 0.4582  | 0.36099 | 0.28266 |
|  4 | MRR      | 0.49536 | 0.56347 | 0.58808 | 0.59676 |
|  5 | R_cap    | 0.49536 | 0.47833 | 0.41305 | 0.36259 |
|  6 | Hole     | 0.05263 | 0.05108 | 0.0805  | 0.10124 |
|  7 | Accuracy | 0.49536 | 0.63158 | 0.72136 | 0.78638 |

5. Hybrid weighted, ClickHouse-style (BM25 / max BM25 + cosine similarity, alpha 0.5, 2000 per branch)

Run with the earlier version of `evaluate_hybrid.py`; equivalent to `--norm max --window 2000` now.

|    | metric   |     k=1 |     k=2 |     k=5 |    k=10 |
|---:|:---------|--------:|--------:|--------:|--------:|
|  0 | NDCG     | 0.44427 | 0.42983 | 0.39504 | 0.36691 |
|  1 | MAP      | 0.06436 | 0.09482 | 0.12405 | 0.14462 |
|  2 | Recall   | 0.06436 | 0.10256 | 0.14826 | 0.18993 |
|  3 | P        | 0.4644  | 0.42724 | 0.34056 | 0.26997 |
|  4 | MRR      | 0.47059 | 0.52632 | 0.5531  | 0.56259 |
|  5 | R_cap    | 0.47059 | 0.44118 | 0.38891 | 0.35136 |
|  6 | Hole     | 0.06502 | 0.07276 | 0.09102 | 0.10464 |
|  7 | Accuracy | 0.47059 | 0.58204 | 0.68111 | 0.75232 |

6. Hybrid RRF, ClickHouse-style (k=30, BM25 weight 3, vector weight 1, 2000 per branch)

Run with the earlier version of `evaluate_hybrid_rrf.py` (ROW_NUMBER ranks); close to `--rrf-k 30 --fts-weight 3 --window 2000` now.

|    | metric   |     k=1 |     k=2 |     k=5 |    k=10 |
|---:|:---------|--------:|--------:|--------:|--------:|
|  0 | NDCG     | 0.46285 | 0.43507 | 0.39779 | 0.36656 |
|  1 | MAP      | 0.06898 | 0.09846 | 0.12669 | 0.14634 |
|  2 | Recall   | 0.06898 | 0.1042  | 0.14832 | 0.1864  |
|  3 | P        | 0.47988 | 0.43344 | 0.3387  | 0.2644  |
|  4 | MRR      | 0.47988 | 0.53251 | 0.55893 | 0.56776 |
|  5 | R_cap    | 0.47988 | 0.44737 | 0.38705 | 0.3443  |
|  6 | Hole     | 0.05573 | 0.06192 | 0.0904  | 0.10588 |
|  7 | Accuracy | 0.47988 | 0.58514 | 0.68111 | 0.74923 |

## trec-covid (171,332 docs, 50 queries)

Same machine and engine versions as nfcorpus. Every load and every query run used one engine at a time, with nothing
else running. Each BM25 engine ran three rounds; NDCG was identical across rounds and the time is the mean of the three.
All engines return the top 2000 hits, and all 50 queries are scored.

### BM25

| engine | setup | NDCG@1 | NDCG@5 | NDCG@10 | Recall@10 | avg query time |
|:--|:--|--:|--:|--:|--:|--:|
| Manticore 32.1.3 | `trec_covid_es_like1` (same settings as nfcorpus) | **0.83** | **0.77408** | **0.71139** | **0.02040** | 23.5 ms |
| SereneDB 26.12.1 | tuned on nfcorpus: title ^0.5 OR content, k1 2.0, b 0.75 | 0.78 | 0.73265 | 0.68105 | 0.01885 | **4.4 ms** |
| ClickHouse 26.11 | term-postings BM25, title x1.5 | 0.82 | 0.71926 | 0.67638 | n/a | 19.0 ms |
| SereneDB 26.12.1 | baseline (ClickHouse query shape): title ^1.5, k1 1.2, b 0.75 | 0.78 | 0.68090 | 0.64287 | 0.01782 | 4.6 ms |

- The nfcorpus tuning carries over: +0.038 NDCG@10 over the SereneDB baseline. Manticore is still 0.03 ahead on
  trec-covid; nothing was tuned on trec-covid.
- Per-round times (ms): SereneDB baseline 4.9 / 4.6 / 4.2, tuned 4.6 / 4.3 / 4.4, Manticore 25.6 / 22.5 / 22.3,
  ClickHouse 23.0 / 16.6 / 17.4.
- The ClickHouse `evaluate.py` hardcodes `term_postings` and `dict_bm25_idf` (no suffix) for table names starting with
  `trec`. The postings, IDF table and dictionary were built with the nfcorpus SQL above (`nfcorpus` → `trec_covid`),
  then renamed to those names.

Load time, one engine at a time:

| engine | load |
|:--|--:|
| SereneDB BM25 table (COPY + inverted index) | 2.3 s (insert 1.1 s, index 1.2 s) |
| SereneDB hybrid table (+ HNSW, 1024 dims) | 253 s (index 35 s; most of the rest is client CPU sending vectors) |
| Manticore (`--index-es-like`) | 36 s |
| ClickHouse (`benachmarking-ch` prepare, NLTK on the client) + postings/IDF SQL | 227 s + 3 s |

### Vector and hybrid (SereneDB)

On trec-covid the stella query instruction matters a lot. Queries encoded as documents (the ClickHouse-script default
used for the nfcorpus table above) give vector NDCG@10 0.483. With `--query-prompt` the same index gives 0.823.
An exact brute-force cosine search over the `.npy` file gives the same numbers (0.48330 / 0.82340), so the HNSW index
loses nothing and the resumed embedding file is intact. On nfcorpus the prompt hardly changes anything (0.41242 →
0.41345 exact).

With `--query-prompt`:

| method | settings | NDCG@1 | NDCG@10 | Recall@10 | avg query time |
|:--|:--|--:|--:|--:|--:|
| Hybrid weighted (docs) | **alpha 0.7**, min-max per branch, 100 per branch | 0.89 | **0.84304** | **0.02331** | 9.2 ms |
| Hybrid RRF (docs) | k=60, equal weights, 100 per branch | 0.87 | 0.83914 | 0.02298 | 8.9 ms |
| Vector | HNSW cosine, top 2000 | **0.90** | 0.82340 | 0.02248 | 20.8 ms |
| BM25 tuned | (from the table above) | 0.78 | 0.68105 | 0.01885 | 4.4 ms |

Alpha sweep (alpha = vector weight):

| alpha | NDCG@1 | NDCG@10 | Recall@10 |
|--:|--:|--:|--:|
| 0.1 | 0.80 | 0.66947 | 0.01824 |
| 0.3 | 0.83 | 0.72805 | 0.02007 |
| 0.5 | 0.90 | 0.81005 | 0.02166 |
| 0.7 | 0.89 | **0.84304** | 0.02331 |
| 0.8 | 0.89 | 0.83311 | 0.02307 |
| 0.9 | 0.90 | 0.82670 | 0.02258 |
| vector only | 0.90 | 0.82340 | 0.02248 |

Unlike nfcorpus, BM25 adds real value here: hybrid at alpha 0.7 is +0.020 over vector alone, and RRF +0.016.

Without the query prompt (documents-style queries, for comparison with the nfcorpus table): vector 0.48330, RRF
0.70050, best weighted 0.66678 (alpha 0.3).

Commands:

```shell
python -m benchmark.serenedb.prepare data/trec-covid/corpus.jsonl --table-name trec_covid --recreate
python -m benchmark.serenedb.prepare_hybrid data/trec-covid/corpus.jsonl --table-name trec_covid_hybrid --recreate --embeddings-file data/trec-covid/stella_400m_embeddings.npy
python -m benchmark.serenedb.evaluate --data-paths data/trec-covid --table-names trec_covid --title-boost 0.5 --k1 2.0 --b 0.75
python -m benchmark.serenedb.evaluate_vector --data-paths data/trec-covid --table-names trec_covid_hybrid --query-prompt
python -m benchmark.serenedb.evaluate_hybrid --data-paths data/trec-covid --table-names trec_covid_hybrid --alpha 0.7 --query-prompt
python -m benchmark.serenedb.evaluate_hybrid_rrf --data-paths data/trec-covid --table-names trec_covid_hybrid --query-prompt
python -m benchmark.manticore.prepare data/trec-covid/corpus.jsonl trec_covid_es_like1 --index-es-like
python -m benchmark.manticore.evaluate data/trec-covid test trec_covid_es_like1 --limit-k 2000 --no-drop-empty
# ClickHouse (from benachmarking-ch; postings/IDF SQL as for nfcorpus, then rename to term_postings / dict_bm25_idf):
python -m benchmark.clickhouse.prepare data/trec-covid/corpus.jsonl --table-name trec_covid --database lis --host localhost --port 8123
python -m benchmark.clickhouse.evaluate --data-paths data/trec-covid --splits test --table-names trec_covid --database lis --host localhost --port 8123
```

## Vector and hybrid: SereneDB vs Manticore 32.1.3 vs ClickHouse 26.11

All three engines get the same stella-400m document vectors (from the `.npy` files) and the same cached query vectors
([benchmark/hybrid_compare](benchmark/hybrid_compare), commands in the README). Every load and every query run was done
one engine at a time, never two engines at once. Each figure is the mean of 3 rounds over all queries; the
NDCG/Recall are from round 1 of the first load.

- Vector: HNSW cosine, top 100. SereneDB and ClickHouse use their default search ef; Manticore uses its default
  (ef 10, oversampling 3, rescore on) with `LIMIT 100`.
- Text branch: each engine's own BM25. SereneDB uses the tuned setup (title ^0.5 OR content, k1 2.0, b 0.75).
  Manticore uses the es_like table with `bm25f(1.2,0.75)`. ClickHouse uses the benachmarking-ch hybrid FTS SQL
  (NLTK tokens, title x1.5, term_stats IDF).
- RRF: k=60, equal weights, 100 per branch. Manticore uses its native `OPTION fusion_method='rrf'`. SereneDB uses
  its docs pattern and ClickHouse uses SQL `rank()`, both with the same formula.
- Weighted: `(1-alpha)·text + alpha·vector`. SereneDB min-max normalises each branch over 100 candidates per branch.
  ClickHouse uses the benachmarking-ch formula (BM25/max + max(cos, 0)) over 2000 candidates. **Manticore has
  RRF only**: its manual lists no weighted/score fusion, so it has no weighted row.
- Query prompt: "prompt" means queries are encoded with the stella query instruction. "no prompt" means they are
  encoded as documents, like the ClickHouse scripts and the earlier slide numbers.

### trec-covid (171,332 docs, 50 queries)

With the query prompt:

| engine | method | NDCG@1 | NDCG@10 | Recall@10 | avg query time |
|:--|:--|--:|--:|--:|--:|
| Manticore | RRF (native) | 0.92 | **0.85627** | **0.02377** | 33.0 ms |
| SereneDB | RRF | **0.94** | 0.84910 | 0.02321 | 4.1 ms |
| SereneDB | weighted alpha 0.7 | 0.92 | 0.84531 | 0.02318 | 3.9 ms |
| ClickHouse | RRF | 0.93 | 0.83449 | 0.02312 | 134.8 ms |
| SereneDB | weighted alpha 0.5 | **0.94** | 0.82806 | 0.02241 | 3.9 ms |
| Manticore | vector | 0.90 | 0.82452 | 0.02253 | 3.3 ms |
| ClickHouse | vector | 0.90 | 0.82343 | 0.02248 | 12.5 ms (19.6 / 9.1 / 8.8) |
| SereneDB | vector | 0.90 | 0.82340 | 0.02248 | 3.0 ms |
| ClickHouse | weighted alpha 0.7 | 0.90 | 0.81723 | 0.02288 | 542.6 ms |
| ClickHouse | weighted alpha 0.5 | 0.88 | 0.78501 | 0.02166 | 553.7 ms |

Without the query prompt:

| engine | method | NDCG@1 | NDCG@10 | Recall@10 | avg query time |
|:--|:--|--:|--:|--:|--:|
| ClickHouse | weighted alpha 0.7 | 0.89 | **0.81673** | **0.02298** | 544.5 ms |
| ClickHouse | weighted alpha 0.5 | 0.88 | 0.79641 | 0.02263 | 545.4 ms |
| Manticore | RRF (native) | 0.89 | 0.78973 | 0.02157 | 32.9 ms |
| SereneDB | RRF | 0.89 | 0.71735 | 0.01923 | 3.6 ms |
| ClickHouse | RRF | 0.81 | 0.71662 | 0.01983 | 143.7 ms |
| SereneDB | weighted alpha 0.5 | 0.88 | 0.66256 | 0.01759 | 3.8 ms |
| SereneDB | weighted alpha 0.7 | 0.65 | 0.52024 | 0.01378 | 3.8 ms |
| SereneDB / Manticore | vector | 0.63 | 0.48330 | 0.01265 | 3.3 / 3.2 ms |
| ClickHouse | vector | 0.63 | 0.48252 | 0.01265 | 9.8 ms |

### nfcorpus (3,633 docs, 323 queries)

| engine | method | NDCG@10 prompt | NDCG@10 no prompt | Recall@10 prompt | avg query time (prompt) |
|:--|:--|--:|--:|--:|--:|
| Manticore | vector | **0.41345** | 0.41260 | **0.20916** | 3.4 ms |
| SereneDB | weighted alpha 0.7 | 0.41317 | 0.41214 | 0.20909 | 4.0 ms |
| SereneDB | vector | 0.41277 | 0.41151 | 0.20909 | 3.1 ms |
| ClickHouse | vector | 0.41132 | 0.41020 | 0.20696 | 5.9 ms |
| SereneDB | weighted alpha 0.5 | 0.40327 | 0.40440 | 0.20133 | 4.1 ms |
| Manticore | RRF (native) | 0.39319 | 0.39523 | 0.19536 | 3.6 ms |
| SereneDB | RRF | 0.39221 | 0.39696 | 0.19689 | 3.9 ms |
| ClickHouse | weighted alpha 0.7 | 0.37618 | 0.37462 | 0.18918 | 69.6 ms |
| ClickHouse | RRF | 0.37221 | 0.37272 | 0.18396 | 30.1 ms |
| ClickHouse | weighted alpha 0.5 | 0.35460 | 0.35801 | 0.17810 | 69.6 ms |

On nfcorpus BM25 adds nothing on top of vectors for any engine, so vector alone is about as good as hybrid gets.

### Reading the numbers

- **Vector quality is the same on all three engines.** All of them come within 0.002 NDCG@10 of the exact search
  (see recall below). The query prompt is what matters on trec-covid (0.483 → 0.823). On nfcorpus it barely matters.
- **Best hybrid on trec-covid (prompt on): Manticore native RRF 0.856, then SereneDB RRF 0.849.** The vector
  branch is the same everywhere, so the gap comes from BM25: Manticore's BM25 is the strongest on trec-covid (0.711
  vs SereneDB tuned 0.681 vs ClickHouse 0.676, see the BM25 table above).
- **Speed:** SereneDB answers hybrid queries in about 4 ms on trec-covid. That is 8x faster than Manticore RRF
  (33 ms), about 35x faster than ClickHouse RRF (135 ms) and over 100x faster than ClickHouse weighted (about
  545 ms, 2000 candidates per branch). On vector-only queries SereneDB and Manticore are both about 3 ms and
  ClickHouse is 9–20 ms.
- **Without the prompt, ClickHouse weighted wins on trec-covid (0.817).** Its BM25/max + cosine formula over 2000
  candidates holds up when the vector branch is weak. SereneDB's min-max weighting over 100 candidates does not:
  at alpha 0.7 it falls to 0.520. With weak vectors use RRF or a low alpha. With the prompt, SereneDB weighted
  alpha 0.7 (0.845) beats ClickHouse weighted (0.817).
- These SereneDB numbers differ from the "Vector and hybrid (SereneDB)" section above for two reasons. Vector there
  returned the top 2000 rather than 100 (20.8 ms vs 3.0 ms). Hybrid there used baseline BM25 rather than tuned
  (RRF 0.839 vs 0.849).

### Comparison with the slide numbers (early 2026)

The slide's vector numbers (ClickHouse vector 0.48281 trec-covid / 0.41184 nfcorpus) match today's no-prompt runs
(0.48252 / 0.41020). So the slide was measured without the query prompt.

- nfcorpus "CH Hybrid" 0.354 matches ClickHouse weighted alpha 0.5 here (0.355 / 0.358).
- nfcorpus "MC FTS + CH vector" was 0.373. Manticore's native RRF now gets 0.395 without the prompt.
- trec-covid "MC FTS + CH vector" was 0.764. Manticore's native RRF now gets 0.790 without the prompt and 0.856
  with it.
- trec-covid "CH Hybrid" was 0.708. That is close to ClickHouse RRF here (0.717). ClickHouse weighted gets 0.796
  without the prompt. I did not track down which settings the slide used.
- The slide says Manticore has no hybrid search. That no longer holds: 32.1.3 has native RRF (`match()` +
  `knn()` with `OPTION fusion_method='rrf'`). It has no weighted fusion.

### Load times (3 loads each, one engine at a time)

| engine | nfcorpus | trec-covid |
|:--|--:|--:|
| SereneDB (insert vectors + inverted index with HNSW) | 5.5 s (index 0.7 s) | 270 s (274 / 270 / 266; index 37 s) |
| ClickHouse (NLTK on the client + OPTIMIZE FINAL + term_stats) | 9.0 s | 296 s (303 / 293 / 291; OPTIMIZE 26 s, term_stats 3 s) |
| Manticore (insert + FLUSH RAMCHUNK + OPTIMIZE cutoff=1) | 14.1 s | 510 s (519 / 516 / 496; insert about 354 s) |

### Do repeated loads return the same vector-search docs?

Each engine's table was dropped and loaded 3 times from the same `.npy` file. After each load the same vector query
was run (round 1 of each load). The table compares the loads with each other and with an exact brute-force cosine
top-k (`benchmark.hybrid_compare.exact`):

- overlap@k: the share of the top-k that two loads have in common, averaged over every pair of loads.
- identical@k: the share of queries whose top-k is the same, in the same order, after all 3 loads.
- recall@k vs exact: how much of the exact top-k each load returns.

| dataset | engine | prompt | overlap@10 | identical@10 | identical@100 | recall@10 vs exact | recall@100 vs exact |
|:--|:--|:--|--:|--:|--:|--:|--:|
| trec-covid | SereneDB | yes | 0.9987 | 0.98 | 0.80 | 0.998–1.000 | 0.995–0.996 |
| trec-covid | SereneDB | no | 1.0000 | 1.00 | 0.80 | 0.996 | 0.997 |
| trec-covid | Manticore | yes | 1.0000 | 1.00 | 0.92 | 0.994 | 0.977–0.983 |
| trec-covid | Manticore | no | 1.0000 | 1.00 | 0.82 | 1.000 | 0.984–0.989 |
| trec-covid | ClickHouse | yes | 1.0000 | 1.00 | 0.70 | 0.998 | 0.992 |
| trec-covid | ClickHouse | no | 0.9987 | 0.96 | 0.84 | 0.990–0.992 | 0.995 |
| nfcorpus | SereneDB | yes | 0.9961 | 0.95 | 0.53 | 0.993–0.994 | 0.989–0.990 |
| nfcorpus | SereneDB | no | 0.9961 | 0.95 | 0.56 | 0.994–0.998 | 0.992 |
| nfcorpus | Manticore | yes | 0.9977 | 0.97 | 0.74 | 0.993–0.996 | 0.974–0.979 |
| nfcorpus | Manticore | no | 0.9979 | 0.98 | 0.78 | 0.990–0.991 | 0.978–0.979 |
| nfcorpus | ClickHouse | yes | 0.9775 | 0.71 | 0.06 | 0.979–0.988 | 0.976–0.980 |
| nfcorpus | ClickHouse | no | 0.9804 | 0.73 | 0.08 | 0.981–0.987 | 0.978–0.983 |

Hybrid RRF (prompt) across the 3 loads:

| dataset | engine | overlap@10 | identical@10 |
|:--|:--|--:|--:|
| trec-covid | SereneDB | 0.9973 | 0.82 |
| trec-covid | Manticore | 0.9893 | 0.96 |
| trec-covid | ClickHouse | 1.0000 | 1.00 |
| nfcorpus | SereneDB | 0.9943 | 0.91 |
| nfcorpus | Manticore | 0.9967 | 0.96 |
| nfcorpus | ClickHouse | 0.9762 | 0.66 |

Answer: **no engine returns exactly the same docs after a reload.** HNSW graph building most likely depends on insert and
thread order. Still, more than 99% of the top 10 is shared between loads for SereneDB and Manticore. ClickHouse
shares 98% on nfcorpus.

The differences do not change quality. NDCG@10 moves by at most 0.002 between loads, and every load returns over 97%
of the exact top 100. Within one load, the same query returns the same ids every round for all engines on
nfcorpus. On trec-covid, SereneDB hybrid and all ClickHouse modes sometimes reorder results between rounds. Most of
these are tied scores beyond the top 10. Only 1 of 50 queries (SereneDB RRF) had a different top-10 set.

### Weighted RRF (vector : BM25), SereneDB and Manticore

Same tables as above (the third load), one engine at a time, 3 rounds each. Set with
`benchmark.hybrid_compare.evaluate --mode rrf --vec-weight W --fts-weight 1`. Manticore uses its native
`fusion_weights=(text=…, dense=…)`. NDCG@10:

| vector : BM25 | SereneDB nfcorpus prompt | SereneDB trec-covid prompt | Manticore nfcorpus prompt | Manticore trec-covid prompt | SereneDB trec-covid no prompt | Manticore trec-covid no prompt |
|:--|--:|--:|--:|--:|--:|--:|
| 0.5 : 1 | 0.38322 | 0.82451 | 0.38117 | 0.83893 | 0.73669 | 0.78112 |
| 0.67 : 1 | 0.38497 | 0.83503 | 0.38571 | 0.84049 | **0.74538** | **0.79716** |
| 1 : 1 | 0.39203 | 0.84846 | 0.39305 | **0.85635** | 0.71698 | 0.79105 |
| 1.5 : 1 | 0.39740 | 0.84992 | 0.39713 | 0.85503 | 0.63902 | 0.66570 |
| 2 : 1 | 0.40065 | 0.85336 | 0.40191 | 0.85103 | 0.60786 | 0.60996 |
| 3 : 1 | 0.40509 | **0.85458** | 0.40703 | 0.85413 | 0.56247 | 0.56106 |
| 5 : 1 | **0.40992** | 0.84667 | **0.41151** | 0.84907 | 0.51961 | 0.52457 |

nfcorpus without the prompt follows the same pattern as with it (SereneDB 0.398 at 1 : 1, 0.408 at 3 : 1, 0.411 at
5 : 1). With the query prompt, 3 : 1 is SereneDB's best compromise across both datasets: 0.405 / 0.855, against
0.392 / 0.848 at equal weights. Without the prompt, the vector weight has to go down instead. Query times are
unchanged by the weights: SereneDB 3–4 ms, Manticore about 3 ms on nfcorpus and 26 ms on trec-covid.
