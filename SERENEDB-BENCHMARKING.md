# SereneDB: hybrid search with RRF

This is the SereneDB v26.12.1 hybrid search setup, using RRF (Reciprocal Rank Fusion), measured on nfcorpus and
trec-covid. Queries are embedded the same way as the documents (no stella query prompt). It is taken from the runs
in [RESULTS-SERENEDB.md](RESULTS-SERENEDB.md): local Docker on an Apple M4 Pro, one engine at a time, mean of 3
rounds. The query time is the SereneDB round trip and does not include embedding the query.

## The setting

| part | setting |
|:--|:--|
| Text analysis | one inverted index on `title` + `content`: lowercase, English stop words, English stemmer |
| BM25 | `title @@ q` with boost **0.5** OR `content @@ q`, `BM25(idx.tableoid, k1 = 2.0, b = 0.75)` |
| Vectors | stella-400m, 1024 dims; HNSW cosine (`m = 32, ef_construction = 200`), default search ef |
| Fusion | **RRF, BM25 weight 1, vector weight 0.67**: score = 1/(60 + BM25 rank) + 0.67/(60 + vector rank), 100 candidates per branch |
| Results | top 100 |

RRF uses only each document's position in the BM25 list and in the vector list, not the raw scores. The weights say
how much each list counts: here the BM25 list counts about 1.5 times as much as the vector list.

## Results: hybrid search (RRF)

| dataset | NDCG@1 | NDCG@10 | Recall@10 | avg query time |
|:--|--:|--:|--:|--:|
| nfcorpus (3,633 docs, 323 queries) | 0.47195 | **0.38986** | 0.19757 | 3.2 ms |
| trec-covid (171,332 docs, 50 queries) | 0.82131 | **0.74538** | 0.02059 | 3.8 ms |

The same data with BM25 only and vector only (NDCG@10):

| search | nfcorpus | trec-covid |
|:--|--:|--:|
| BM25 only (tuned) | 0.33083 | 0.68105 |
| Vector only | **0.41151** | 0.48330 |
| **Hybrid RRF (this setting)** | 0.38986 | **0.74538** |

On trec-covid hybrid is clearly the best: +0.064 over BM25 and +0.262 over vector search. On nfcorpus vector search
alone is 0.022 better, because BM25 adds nothing there.

## RRF weights: vector vs BM25

Each list's weight was varied, without the query prompt (NDCG@10):

| vector : BM25 | SereneDB nfcorpus | SereneDB trec-covid | Manticore nfcorpus | Manticore trec-covid |
|:--|--:|--:|--:|--:|
| 0.5 : 1 | 0.38708 | 0.73669 | 0.38687 | 0.78112 |
| **0.67 : 1** | 0.38986 | **0.74538** | 0.39033 | **0.79716** |
| 1 : 1 (equal) | 0.39802 | 0.71698 | 0.39516 | 0.79105 |
| 1.5 : 1 | 0.40162 | 0.63902 | 0.40505 | 0.66570 |
| 2 : 1 | 0.40321 | 0.60786 | 0.40644 | 0.60996 |
| 3 : 1 | 0.40753 | 0.56247 | 0.40919 | 0.56106 |
| 5 : 1 | **0.41063** | 0.51961 | **0.41152** | 0.52457 |

- Without the prompt the vectors are weak on trec-covid (0.483 alone), so giving them more weight hurts it fast.
  0.67 : 1 is the best there for both engines.
- On nfcorpus more vector weight keeps helping, but the gain is small (0.390 at 0.67 : 1, 0.411 at 5 : 1) next to
  the trec-covid loss.
- With the query prompt the picture flips and 3 : 1 is best (0.405 / 0.855); see RESULTS-SERENEDB.md.

## Compared with Manticore and ClickHouse

All three engines got the same document and query vectors, and every run was done one engine at a time. Full
details: [RESULTS-SERENEDB.md](RESULTS-SERENEDB.md#vector-and-hybrid-serenedb-vs-manticore-3213-vs-clickhouse-2611).

Hybrid search with RRF (k = 60, 100 per branch):

| engine | vector : BM25 | nfcorpus NDCG@10 | nfcorpus time | trec-covid NDCG@10 | trec-covid time |
|:--|:--|--:|--:|--:|--:|
| **SereneDB 26.12.1** | **0.67 : 1 (this setting)** | 0.38986 | **3.2 ms** | 0.74538 | **3.8 ms** |
| Manticore 32.1.3 (native RRF) | 0.67 : 1 | 0.39033 | 3.3 ms | **0.79716** | 26.3 ms |
| SereneDB 26.12.1 | 1 : 1 | **0.39696** | 4.1 ms | 0.71735 | 3.6 ms |
| Manticore 32.1.3 (native RRF) | 1 : 1 | 0.39523 | 3.5 ms | 0.78973 | 32.9 ms |
| ClickHouse 26.11 | 1 : 1 | 0.37272 | 29.8 ms | 0.71662 | 143.7 ms |

ClickHouse was run with equal weights (1 : 1) only. The 1 : 1 rows are from the main comparison run and the
0.67 : 1 rows from the weight sweep, both on the same tables.

For reference, vector search only and BM25 only:

| engine | search | nfcorpus NDCG@10 | nfcorpus time | trec-covid NDCG@10 | trec-covid time |
|:--|:--|--:|--:|--:|--:|
| SereneDB 26.12.1 | vector only | 0.41151 | 3.4 ms | 0.48330 | 3.3 ms |
| Manticore 32.1.3 | vector only | 0.41260 | 3.4 ms | 0.48330 | 3.2 ms |
| ClickHouse 26.11 | vector only | 0.41020 | 5.8 ms | 0.48252 | 9.8 ms |
| SereneDB 26.12.1 | BM25 only (tuned) | 0.33083 | 0.7 ms | 0.68105 | 4.4 ms |
| Manticore 32.1.3 | BM25 only | 0.32933 | 1.7 ms | 0.71139 | 23.5 ms |
| ClickHouse 26.11 | BM25 only | 0.30259 | 5.0 ms | 0.67638 | 19.0 ms |

- Vector quality is the same on all three engines: each is within 0.002 NDCG@10 of an exact brute-force search.
- Manticore's hybrid is 0.052 better on trec-covid because its BM25 is stronger there (0.711 vs 0.681). Without a
  query prompt the vectors are weak on trec-covid, so the BM25 side decides most of the result.
- SereneDB answers hybrid queries on trec-covid in about 4 ms: 7x faster than Manticore and about 38x faster than
  ClickHouse.

## Notes

- The tuned BM25 beats the baseline (title boost 1.5, k1 1.2) on both datasets on its own: 0.331 vs 0.319 on
  nfcorpus and 0.681 vs 0.643 on trec-covid.
- Equal weights (1 : 1) are a simpler alternative: 0.397 on nfcorpus and 0.717 on trec-covid.

## Commands

```shell
python -m benchmark.serenedb.prepare_hybrid data/nfcorpus/corpus.jsonl --table-name nfcorpus_hybrid --recreate --embeddings-file data/nfcorpus/stella_400m_embeddings.npy
python -m benchmark.serenedb.prepare_hybrid data/trec-covid/corpus.jsonl --table-name trec_covid_hybrid --recreate --embeddings-file data/trec-covid/stella_400m_embeddings.npy

python -m benchmark.hybrid_compare.evaluate --engine serenedb --mode rrf --vec-weight 0.67 --fts-weight 1 --no-query-prompt --rounds 3 --data-path data/nfcorpus --table nfcorpus_hybrid
python -m benchmark.hybrid_compare.evaluate --engine serenedb --mode rrf --vec-weight 0.67 --fts-weight 1 --no-query-prompt --rounds 3 --data-path data/trec-covid --table trec_covid_hybrid
```

The `serenedb` engine in `benchmark.hybrid_compare` already uses the tuned BM25 (title boost 0.5, k1 2.0, b 0.75),
RRF k = 60 and 100 candidates per branch by default. The same `--vec-weight` / `--fts-weight` options work for
`--engine manticore` (native `fusion_weights`) and `--engine clickhouse`.
