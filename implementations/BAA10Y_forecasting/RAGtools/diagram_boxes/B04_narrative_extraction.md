# Box 4: Narrative extraction

**In the diagram:** "drop table-like lines, group text", `narrative_extraction.py`.
**Feeds:** box 6 (Chunk + embed).

## What it does

It keeps the **prose** of each H.4.1 filing: footnotes, notes on new facilities, and changes of
terms. The table lines are dropped. It works by exclusion:

- A line is dropped if it contains a comma-grouped number (`490,027`) or a signed change (`+ 30`). Real table rows have one; prose in these filings never does.
- Short header and boilerplate lines are also dropped.
- What is left is grouped into paragraph-sized chunks.

## Code

| File | Status | Role |
|---|---|---|
| [`rag/narrative_extraction.py`](../../src/baa10y_forecasting/rag/narrative_extraction.py) | existing (Phase B) | [`extract_narrative_chunks(pdf_path, max_chars=800)`](../../src/baa10y_forecasting/rag/narrative_extraction.py#L51) returns `NarrativeChunk` objects (`release_date`, `page`, `text`) |
| [`rag/build_narrative_series.py`](../../src/baa10y_forecasting/rag/build_narrative_series.py) | existing | Runs the extraction over every filing and caches the chunks |

No new code was added to this box. The new index build (box 6) reuses its cache.

## Inputs and outputs

- **Reads:** `h41_pdfs/` (box 1).
- **Writes:** `data/h41_rag/_narrative_chunks_cache.parquet`. Both box 6 (`build_vector_index.py`) and box 13 read it.

## More detail

- Why the H.4.1 text uses this extractor and not the general chunker (`semantic_chunking.py`): [`../chunking_design.md`](../chunking_design.md).
