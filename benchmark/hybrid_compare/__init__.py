"""
Cross-engine vector / hybrid comparison: SereneDB, Manticore and ClickHouse queried with identical query vectors.

    query_vectors  encode each test query once (stella-400m, with or without the query prompt) and cache it
    exact          brute-force cosine top-k over the saved document embeddings (reference for ANN recall)
    engines        one adapter per engine: vector, rrf (same formula everywhere) and native weighted fusions
    evaluate       run one engine/mode, print NDCG etc. and query time, save the ranked ids
    stability      compare saved runs (e.g. after reloading the same data) and against the exact top-k
"""
