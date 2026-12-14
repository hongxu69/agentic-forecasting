# Box 13: Theme scoring and narrative series

**In the diagram:** "3 fixed themes (`lexicons.py`)", "+ discovered text signals, scored per filing".
**Fed by:**

- box 6: the narrative chunks and their E5 vectors;
- box 11, "text specs".

**Feeds:** box 14.

## What it does

It turns the **prose** of each filing into weekly numbers. There are two kinds:

1. **Three fixed themes (Phase B, existing).** For credit stress, liquidity stress and intervention:
   - each chunk gets a keyword frequency, a BM25 score and an E5 similarity to a fixed query;
   - each component is normalized with frozen calibration bounds, and the three are combined with equal weights;
   - the result is aggregated per filing, as the median and the max.
2. **Discovered text signals (new).** For each spec from box 11 whose source is text, `SignalBuilder` scores **that filing's own chunks**:
   - `text_similarity`: the E5 cosine similarity between the spec's query and the filing's chunks, as the best chunk (`max`) or the mean of the best three (`mean_top3`). It uses the vectors already stored in box 7, so nothing is re-embedded.
   - `keyword_count`: how many of the filing's chunks mention any keyword.

   The spec's backward-looking transform is then applied, as in box 12.

## Code

| File | Status | Role |
|---|---|---|
| [`rag/lexicons.py`](../../src/baa10y_forecasting/rag/lexicons.py) | existing | Keyword lists and queries for the three themes, for example `CREDIT_STRESS_EMBED_QUERY` |
| [`rag/narrative_scoring.py`](../../src/baa10y_forecasting/rag/narrative_scoring.py) | existing | `keyword_freq`, `build_bm25_index`, `cosine_similarity_matrix`, `normalize_and_clip`, `combine_magnitude_only`, `aggregate_median_max` |
| [`rag/build_narrative_series.py`](../../src/baa10y_forecasting/rag/build_narrative_series.py) | existing | Phase B build. BM25 and E5 are rebuilt in memory on each run |
| [`rag/signal_builder.py`](../../src/baa10y_forecasting/rag/signal_builder.py) | new | `_similarity_by_filing` and `_keyword_count_by_filing`, reached through [`raw_series`](../../src/baa10y_forecasting/rag/signal_builder.py#L96) |
| [`rag/build_signal_series.py`](../../src/baa10y_forecasting/rag/build_signal_series.py) | new | Writes text signals exactly as it writes table-line signals (box 12) |

Every chunk occurrence counts for the filing that carried it. A footnote reprinted for years
therefore scores in every week it was printed, but its vector is stored only once.

## Inputs and outputs

- **Reads:**
  - Phase B: `data/h41_rag/_narrative_chunks_cache.parquet`;
  - discovered signals: `data/h41_rag/vector_index/` (chunks, occurrences, vectors).
- **Writes:**
  - Phase B: `data/h41_rag/{CreditStress,Liquidity,Intervention}NarrativeScore_{median,max}.parquet`;
  - discovered signals: `data/h41_rag/signals/signal_<name>.parquet` plus `manifest.json`.

## Run it

- Phase B: `.venv/Scripts/python.exe src/baa10y_forecasting/rag/build_narrative_series.py`
- Discovered text signals: the same `build_signal_series.py` command as box 12.

## Tests

`test_text_sources_score_each_filing_on_its_own_chunks` in [`tests/test_signal_builder.py`](../../tests/test_signal_builder.py).

## More detail

- Theme design cards: [`../feature_docs/CreditStressNarrativeScore.md`](../feature_docs/CreditStressNarrativeScore.md), `LiquidityNarrativeScore.md` and `InterventionNarrativeScore.md`.
