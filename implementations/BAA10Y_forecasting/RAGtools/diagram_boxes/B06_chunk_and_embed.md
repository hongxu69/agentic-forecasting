# Box 6: Chunk + embed

**In the diagram:** "H.4.1 chunks + semantic chunks", "E5 vectors, reprints stored once".
**Fed by:**

- box 4: H.4.1 narrative chunks;
- box 2: other documents;
- box 5: table-line labels.

**Feeds:**

- box 7 (Vector DB) and box 8 (BM25 index);
- box 13 (Theme scoring), along the right-hand arrow. The Phase B theme scores embed the same chunks in memory.

## What it does

It cuts every document into chunks, gives each **distinct** text one id, dates it by its **first**
appearance, and embeds it with E5.

H.4.1 reprints the same footnotes for years. If every copy were indexed, every top-k result would be
filled with one paragraph. So reprinted text is stored once, and every filing that carried it is
recorded separately.

## Code

| File | Status | Role |
|---|---|---|
| [`rag/semantic_chunking.py`](../../src/baa10y_forecasting/rag/semantic_chunking.py) | new | Chunker for non-H.4.1 documents, [`semantic_chunk_document(text, max_chars, section_headers)`](../../src/baa10y_forecasting/rag/semantic_chunking.py#L95). A chunk never spans two sections, paragraphs stay whole, and a single over-long paragraph falls back to sentence splits |
| [`rag/corpus_index.py`](../../src/baa10y_forecasting/rag/corpus_index.py) | new | See the list below |
| [`rag/build_vector_index.py`](../../src/baa10y_forecasting/rag/build_vector_index.py) | new | The build script: [`h41_chunks`](../../src/baa10y_forecasting/rag/build_vector_index.py#L81), [`extra_chunks`](../../src/baa10y_forecasting/rag/build_vector_index.py#L100) and [`table_line_chunks`](../../src/baa10y_forecasting/rag/build_vector_index.py#L127) produce the three sources, and [`main`](../../src/baa10y_forecasting/rag/build_vector_index.py#L146) adds them to the index |

What `corpus_index.py` provides:

- [`CorpusChunk`](../../src/baa10y_forecasting/rag/corpus_index.py#L44): one chunk occurrence.
- [`chunk_id_for`](../../src/baa10y_forecasting/rag/corpus_index.py#L65): a content hash per document family.
- [`collapse_occurrences`](../../src/baa10y_forecasting/rag/corpus_index.py#L70): keeps the distinct chunks, each dated by its first appearance, plus every occurrence.
- [`E5Embedder`](../../src/baa10y_forecasting/rag/corpus_index.py#L97): `intfloat/e5-base`, with the `passage:` and `query:` prefixes E5 was trained with.

Document families:

| Family | What it holds | Dated at |
|---|---|---|
| `h41` | H.4.1 narrative text | `YYYYMMDD1630` |
| `fomc` | FOMC documents | Date from box 2 |
| `other` | Any other document | Date from box 2 |
| `h41_table` | One label per table line | First filing that printed the line |

## Inputs and outputs

- **Reads:**
  - `data/h41_rag/_narrative_chunks_cache.parquet` (box 4);
  - `unstructured_data/` (box 2);
  - `data/h41_rag/table_store/` (box 5).
- **Writes:** the vector index under `data/h41_rag/vector_index/` (boxes 7 and 8).

## Run it

```
.venv/Scripts/python.exe src/baa10y_forecasting/rag/build_vector_index.py [--rebuild] [--h41-limit N] [--skip-h41] [--skip-extra] [--skip-table-lines]
```

The build is incremental: it embeds only text not already indexed. Run it after boxes 4 and 5.

## Tests

In [`tests/test_rag_retrieval.py`](../../tests/test_rag_retrieval.py):

- `test_reprinted_text_is_dated_by_first_dated_appearance`;
- `test_re_adding_known_text_embeds_nothing_but_can_redate_it`;
- `test_semantic_chunks_respect_sections_and_keep_bullet_lists_whole`.

## More detail

- [`../chunking_design.md`](../chunking_design.md)
