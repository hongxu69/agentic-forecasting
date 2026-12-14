# Box 7: Vector DB

**In the diagram:** "Chroma, cosine", "17,112 chunks".
**Fed by:** box 6. **Feeds:** box 9 (Hybrid retriever), and box 12/13's text sources through `SignalBuilder`.

## What it does

It keeps the E5 vector of every distinct chunk on disk, so that a search, the discovery agent's tools
and the signal builder never re-embed the corpus. Each vector carries the chunk's `file_date` and
`doc_family` as metadata, so Chroma can apply the date cut-off inside the search itself.

## Code

| File | Status | Role |
|---|---|---|
| [`rag/corpus_index.py`](../../src/baa10y_forecasting/rag/corpus_index.py) | new | [`CorpusIndex(index_dir, embedder, collection_name)`](../../src/baa10y_forecasting/rag/corpus_index.py#L128) |
| [`rag/paths.py`](../../src/baa10y_forecasting/rag/paths.py) | changed | `vector_index_dir()` |

`CorpusIndex` methods:

- [`add(chunks)`](../../src/baa10y_forecasting/rag/corpus_index.py#L213) embeds and stores only chunks it doesn't already hold, and can re-date known text to an earlier appearance.
- [`query_similar(text, n, where)`](../../src/baa10y_forecasting/rag/corpus_index.py#L176) runs a cosine search with a Chroma metadata filter, such as `file_date <= cut-off`.
- [`get_embeddings(ids)`](../../src/baa10y_forecasting/rag/corpus_index.py#L184) returns stored vectors. `SignalBuilder` uses them to score `text_similarity` signals without re-embedding.
- [`load_chunks()`](../../src/baa10y_forecasting/rag/corpus_index.py#L196) and [`load_occurrences()`](../../src/baa10y_forecasting/rag/corpus_index.py#L201) read the parquet tables that sit next to the collection.

## Inputs and outputs

Everything lives under `data/h41_rag/vector_index/` (gitignored):

| Path | Contents |
|---|---|
| `chroma/` | Persistent collection `h41_corpus_e5_base`, cosine space |
| `chunks.parquet` | One row per distinct chunk: `chunk_id`, `text`, `doc_family`, `doc_type`, `source_file`, `file_date`, `section`, `page` |
| `occurrences.parquet` | One row per (chunk, filing) pair |

## Numbers today

- 17,112 distinct chunks: 16,623 H.4.1 text, 12 FOMC and 477 table-line labels.

## Notes

- `chroma_db_big/` in the use-case folder is the collection that `00_RagPrototype.ipynb` writes. The pipeline does not use it.
