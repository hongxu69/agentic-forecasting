# H.4.1 regime-signal RAG: one description per diagram box

The architecture diagram ([`H41_signal_RAG_diagram.pdf`](H41_signal_RAG_diagram.pdf) in this folder,
interactive version: the *H.4.1 regime-signal RAG* page) numbers each functional box.
Each file below describes one box: what it does, the code behind it (file, class,
function, with links), what it reads and writes, how to run it, and how it is tested.

Read them in number order to follow a document from the Federal Reserve's website to
a validated forecasting covariate.

| Box | Name in the diagram | Main code | Description |
|---:|---|---|---|
| 1 | Federal Reserve H.4.1 PDFs | `crawler_h41.ipynb` (repo root) | [B01_h41_pdfs.md](B01_h41_pdfs.md) |
| 2 | Multi-format loaders | `rag/document_loaders.py` | [B02_multi_format_loaders.md](B02_multi_format_loaders.md) |
| 3 | Structured extraction | `rag/structured_extraction.py`, `rag/table_extraction.py` | [B03_structured_extraction.md](B03_structured_extraction.md) |
| 4 | Narrative extraction | `rag/narrative_extraction.py` | [B04_narrative_extraction.md](B04_narrative_extraction.md) |
| 5 | Table store | `rag/table_store.py`, `rag/build_table_store.py` | [B05_table_store.md](B05_table_store.md) |
| 6 | Chunk + embed | `rag/semantic_chunking.py`, `rag/corpus_index.py`, `rag/build_vector_index.py` | [B06_chunk_and_embed.md](B06_chunk_and_embed.md) |
| 7 | Vector DB | `rag/corpus_index.py` (`CorpusIndex`) | [B07_vector_db.md](B07_vector_db.md) |
| 8 | BM25 index | `rag/hybrid_retriever.py` (`_bm25_for`) | [B08_bm25_index.md](B08_bm25_index.md) |
| 9 | Hybrid retriever | `rag/hybrid_retriever.py` | [B09_hybrid_retriever.md](B09_hybrid_retriever.md) |
| 10 | Task brief | `signal_agent/agent.py` (`build_task_brief`, `build_instruction`) | [B10_task_brief.md](B10_task_brief.md) |
| 11 | Signal-discovery agent (LLM) | `signal_agent/`, `rag/tool_server.py`, `rag/signal_specs.py` | [B11_signal_discovery_agent.md](B11_signal_discovery_agent.md) |
| 12 | Numerical features | `rag/signal_builder.py`, `rag/build_signal_series.py`, `rag/build_structured_series.py` | [B12_numerical_features.md](B12_numerical_features.md) |
| 13 | Theme scoring and narrative series | `rag/narrative_scoring.py`, `rag/lexicons.py`, `rag/signal_builder.py` | [B13_theme_scoring_and_narrative_series.md](B13_theme_scoring_and_narrative_series.md) |
| 14 | Feature store and time alignment | `data.py` (`discovered_signal_specs`), `rag/paths.py` | [B14_feature_store_and_time_alignment.md](B14_feature_store_and_time_alignment.md) |
| 15 | Signal validation gate | `signal_agent/validation_gate.py`, `predictors/location_scale.py` | [B15_signal_validation_gate.md](B15_signal_validation_gate.md) |
| 16 | Forecasting and evaluation | `data.py`, `predictors/`, `01_BAA10Y_multivariate_backtest.ipynb` | [B16_forecasting_and_evaluation.md](B16_forecasting_and_evaluation.md) |

`rag/` means `implementations/BAA10Y_forecasting/src/baa10y_forecasting/rag/`.

## File to box

Use this to go from a file to its box.

| File | Box |
|---|---|
| `crawler_h41.ipynb`, `h41_metadata.json`, `h41_pdfs/` (repo root) | 1 |
| `rag/document_loaders.py`, `unstructured_data/` | 2 |
| `rag/structured_extraction.py`, `rag/table_extraction.py` | 3 |
| `rag/narrative_extraction.py` | 4 |
| `rag/table_store.py`, `rag/build_table_store.py`, `tests/test_table_store.py` | 5 |
| `rag/semantic_chunking.py`, `rag/build_vector_index.py`, `rag/corpus_index.py` (chunk ids, `E5Embedder`) | 6 |
| `rag/corpus_index.py` (`CorpusIndex`) | 7 |
| `rag/hybrid_retriever.py` (BM25 part) | 8 |
| `rag/hybrid_retriever.py`, `tests/test_rag_retrieval.py` | 9 |
| `signal_agent/agent.py` (brief and instruction) | 10 |
| `signal_agent/agent.py`, `signal_agent/tools.py`, `signal_agent/rag_client.py`, `rag/tool_server.py`, `rag/signal_specs.py` | 11 |
| `rag/signal_builder.py` (table-line source, transforms), `rag/build_signal_series.py`, `rag/build_structured_series.py`, `tests/test_signal_builder.py` | 12 |
| `rag/narrative_scoring.py`, `rag/lexicons.py`, `rag/build_narrative_series.py`, `rag/signal_builder.py` (text sources) | 13 |
| `data.py`, `rag/paths.py` | 14 |
| `signal_agent/validation_gate.py`, `predictors/location_scale.py`, `tests/test_validation_gate.py` | 15 |
| `data.py` (service), `predictors/`, `leaderboard.py`, `01_BAA10Y_multivariate_backtest.ipynb` | 16 |

## Related documents

These files map the code. For more depth, see:

- [`../running_the_pipeline.md`](../running_the_pipeline.md): every build command, in order, with expected outputs.
- [`../chunking_design.md`](../chunking_design.md), [`../config_design.md`](../config_design.md): design notes on the text path.
- [`../feature_docs/`](../feature_docs/): one card per hand-built H.4.1 feature.
- [`../../signalDiscoveryAgentDesc.md`](../../signalDiscoveryAgentDesc.md): the discovery agent and the validation gate (boxes 10–15) in depth.

When you change the code in a box, update its file here and its number in the diagram.
