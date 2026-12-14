# Box 2: Multi-format loaders

**In the diagram:** "PDF, DOCX, PPTX, HTML, text, audio", `document_loaders.py`.
**Feeds:** box 6 (Chunk + embed), through `build_vector_index.py`.

## What it does

It turns documents other than H.4.1 filings (FOMC statements, reports, transcripts) into plain text. Each
document gets a **leak-safe release date**: the earliest moment it was public. The date filter in box 9
relies on this date, so an uncertain date is always resolved **late**, never early.

## Code

| File | Status | Role |
|---|---|---|
| [`rag/document_loaders.py`](../../src/baa10y_forecasting/rag/document_loaders.py) | new | One loader per format, plus the date rules |
| [`unstructured_data/`](../../unstructured_data/) | new | The documents indexed alongside the filings (two FOMC PDFs today) |

Key symbols:

- [`LoadedDocument`](../../src/baa10y_forecasting/rag/document_loaders.py#L52): one document, made of `source_file`, `doc_type`, `file_date` (`YYYYMMDDHHMM`, or `None` when no date rule applies), `text` (all pages joined) and `pages` (per-page text).
- [`load_document(path, whisper_model)`](../../src/baa10y_forecasting/rag/document_loaders.py#L151) dispatches on the extension:
  - PDF: pdfplumber;
  - DOCX: docx2txt;
  - PPTX: python-pptx;
  - TXT and MD: read as plain text;
  - HTML: the standard-library parser;
  - MP3 and WAV: transcribed with Whisper.
- [`resolve_file_date(name, opening_text)`](../../src/baa10y_forecasting/rag/document_loaders.py#L104) tries, in order:
  1. a "For release at …" line, via [`date_from_text`](../../src/baa10y_forecasting/rag/document_loaders.py#L75);
  2. an "adopted / amended effective …" line, taking the latest date;
  3. `YYYYMMDD` (end of that day) or `YYYYMM` (end of that month) in the file name, via [`date_from_filename`](../../src/baa10y_forecasting/rag/document_loaders.py#L86).
- [`iter_supported_files(directory)`](../../src/baa10y_forecasting/rag/document_loaders.py#L198) lists the files the index build picks up.

## Inputs and outputs

- **Reads:** any file in `unstructured_data/`, or in `--extra-dir` of `build_vector_index.py`, whose extension is in `SUPPORTED_EXTENSIONS`.
- **Returns:** `LoadedDocument` objects in memory. Box 6 chunks and stores them; this box writes nothing to disk.

## Tests

In [`tests/test_rag_retrieval.py`](../../tests/test_rag_retrieval.py):

- `test_date_from_text` checks the release and effective-date lines.
- `test_filename_dates_lean_late_to_avoid_look_ahead` checks that a month-only file name is dated at the end of the month.

## More detail

- Prototype origin: `00_RagPrototype.ipynb`.
- Design notes: [`../chunking_design.md`](../chunking_design.md).
