Below are results with:

SereneDB v26.12.1 (`serenedb/serenedb:26.12.1`, local Docker on an Apple M4 Pro). Scripts: [benchmark/serenedb](benchmark/serenedb), setup in the README.

- BM25: SereneDB inverted index on `title` + `content` (lowercase, Elasticsearch English stop words, English stemmer),
  `BM25(idx.tableoid, 1.2, 0.75)`, `title @@ q OR content @@ q` with title boost 1.5.
- Vector: stella-400m (1024 dims) document embeddings from `benchmark.serenedb.embed`, HNSW cosine index in the same
  inverted index, query embedded with the same model.
- Hybrid: the patterns from https://serenedb.com/docs/search/hybrid-search (100 candidates per branch, UNION ALL,
  GROUP BY id). The ClickHouse-style settings are kept for comparison.
- Query time is the average SereneDB round trip per query (excludes query embedding).

trec-covid results are in [their own section](#trec-covid-171332-docs-50-queries) below.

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
