# Box 8: BM25 index

**In the diagram:** "built per date cut-off".
**Fed by:** box 6, which writes the chunk texts to `chunks.parquet`. **Feeds:** box 9.

## What it does

It is the exact-term half of the hybrid search. Vector search finds similar meaning; BM25 finds
literal terms such as "PDCF", "Term Asset-Backed Securities Loan Facility" or "Maiden Lane".

The index is **rebuilt for each date cut-off**, using only the chunks published by then. That keeps
later text out of the results and out of the term weights: a word that first appears in 2020 must
not change BM25 scores for a 2008 search.

## Code

| File | Status | Role |
|---|---|---|
| [`rag/hybrid_retriever.py`](../../src/baa10y_forecasting/rag/hybrid_retriever.py) | new | `HybridRetriever._bm25_for(key, mask)` ([line 154](../../src/baa10y_forecasting/rag/hybrid_retriever.py#L154)) builds a `rank_bm25.BM25Okapi` over the eligible chunks and caches it |
| [`rag/narrative_scoring.py`](../../src/baa10y_forecasting/rag/narrative_scoring.py) | existing | `tokenize`, the same tokenizer the Phase B scores use |

`_bm25_for` keeps the last 8 indexes, one per (date bounds, document families) combination. That
argument is `bm25_cache_size` in [`HybridRetriever`](../../src/baa10y_forecasting/rag/hybrid_retriever.py#L117).
An agent session that makes many calls at one cut-off builds the index only once.

## Inputs and outputs

- **Reads:** `data/h41_rag/vector_index/chunks.parquet`.
- **Writes:** nothing. The index lives in memory only.

## Tests

`test_date_filter_applies_to_both_vector_and_bm25` in [`tests/test_rag_retrieval.py`](../../tests/test_rag_retrieval.py).
