# Box 1: Federal Reserve H.4.1 PDFs

**In the diagram:** "weekly balance sheets and footnotes", `crawler_h41.ipynb`.
**Feeds:** box 3 (Structured extraction) and box 4 (Narrative extraction). Box 2 adds non-H.4.1 documents to the same corpus.

## What it does

It downloads every weekly H.4.1 release ("Factors Affecting Reserve Balances of Depository
Institutions") from the Federal Reserve's website as a PDF. It is the raw source for everything else in
the pipeline.

## Code

| File | Status | Role |
|---|---|---|
| [`crawler_h41.ipynb`](../../../../crawler_h41.ipynb) (repo root) | new | Lists the releases under `https://www.federalreserve.gov/releases/h41/`, downloads each `h41.pdf` in parallel, and records what it fetched |
| [`rag/paths.py`](../../src/baa10y_forecasting/rag/paths.py) | changed | `h41_pdfs_dir()` gives the PDF folder to every downstream script |

## Inputs and outputs

- **Writes:** `h41_pdfs/h41_YYYYMMDD.pdf` (repo root, gitignored). The date in the file name is the
  Thursday **release** date. There are 1,376 files, from 2000-04-20 to 2026-08-27.
- **Writes:** `h41_metadata.json`, one record per release: `release_url`, `pdf_url`, `pdf_path`, `release_date`.

## Timing convention used downstream

- The figures describe the **Wednesday before** the release (`timestamp = release_date - 1 day`).
- The filing is public on the release day at **4:30 p.m. ET** (`available_at = YYYYMMDD1630`).

Boxes 3–14 all apply this convention. It is what makes every later lookup leak-safe.

## Run it

Open `crawler_h41.ipynb` at the repo root and run all cells. It skips PDFs that are already
downloaded. `h41_pdfs.7z` is an archived copy of the folder.

## Notes

- Never commit the PDFs or the metadata. Data stays out of git (see `AGENTS.md`).
