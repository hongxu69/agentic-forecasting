# Box 9: Hybrid retriever

**In the diagram:** "vector + BM25, rank fusion 0.5 / 0.5", "date cut-off on both; confidence flag".
**Fed by:** box 7 (Vector DB) and box 8 (BM25 index).
**Feeds:** box 11, "hybrid search": the agent's `search_filings` tool.

## What it does

It answers a text query with the top-k chunks first published within the date bounds. It runs the
vector search and the BM25 search, then combines the two rankings with weighted reciprocal-rank
fusion.

It fixes three problems in the prototype notebook:

1. **The date filter applies to both searches.** The prototype filtered only the vectors.
2. **The fusion is real.** The prototype's fallback quietly returned only the vector results.
3. **Confidence is reported on every search.**

## Code

| File | Status | Role |
|---|---|---|
| [`rag/hybrid_retriever.py`](../../src/baa10y_forecasting/rag/hybrid_retriever.py) | new | See the list below |
| [`tests/test_rag_retrieval.py`](../../tests/test_rag_retrieval.py) | new | Uses a fake embedder, so no model download is needed |

What `hybrid_retriever.py` provides:

- [`HybridRetriever(index, vector_weight=0.5, bm25_weight=0.5, confidence_threshold=0.80, candidates=50, rrf_k=60)`](../../src/baa10y_forecasting/rag/hybrid_retriever.py#L117):
  - [`search(query, k, date_before, date_after, doc_families)`](../../src/baa10y_forecasting/rag/hybrid_retriever.py#L165) returns a `RetrievalResult`: its hits, `confidence`, `needs_web_search` and `n_eligible`. Each hit carries its vector rank and BM25 rank.
  - [`releases_containing(chunk_id, date_before)`](../../src/baa10y_forecasting/rag/hybrid_retriever.py#L232) lists every filing that carried a chunk, up to the cut-off.
- [`eligible_mask`](../../src/baa10y_forecasting/rag/hybrid_retriever.py#L90): undated chunks fail any date bound.
- [`rrf_fuse`](../../src/baa10y_forecasting/rag/hybrid_retriever.py#L108): score = sum over the two rankings of weight / (60 + rank).
- [`normalize_date_bound`](../../src/baa10y_forecasting/rag/hybrid_retriever.py#L40): turns a date into `YYYYMMDDHHMM`. An upper bound means the end of that day.

`confidence` is the mean cosine similarity of the top three vector hits. Below 0.80,
`needs_web_search` is set to tell the caller that the corpus has nothing close.

## Use it

```python
from baa10y_forecasting.rag.corpus_index import CorpusIndex
from baa10y_forecasting.rag.hybrid_retriever import HybridRetriever
from baa10y_forecasting.rag.paths import vector_index_dir

retriever = HybridRetriever(CorpusIndex(vector_index_dir()))
retriever.search("commercial paper funding facility", k=5, date_before="2008-12-31").to_frame()
```

For a forecast made at `as_of`, always pass `date_before=as_of`.

## Tests

- `test_date_filter_applies_to_both_vector_and_bm25`
- `test_no_eligible_chunks_flags_web_search`
- `test_rrf_rewards_agreement_between_retrievers`

## Numbers today

- A search takes 0.1 to 0.4 s, after a one-off model load.
- With a 30 Sep 2008 cut-off, a query for the Commercial Paper Funding Facility (opened October 2008) returns only the September asset-backed commercial paper facility.
