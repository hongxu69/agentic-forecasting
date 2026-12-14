# Box 5: Table store

**In the diagram:** "every table line, by week, 200,078 lines", "`table_store.py`: lookups as of a date".
**Fed by:** box 3 (`table_extraction.py`).
**Feeds:**

- box 6, "line labels": one short text chunk per distinct line, so the vector search can find lines by meaning;
- box 11, "table lookup": the agent's `find_table_lines` and `inspect_table_line` tools;
- box 12: the `table_line` signal source.

## What it does

It stores every number printed in every H.4.1 table, for each week, as a number and not as text.
Embeddings are good at finding text with similar meaning but cannot return exact values, so the
numbers live here and are keyed by week and line item.

Every lookup takes `as_of` and sees only filings public by then: `available_at <= as_of`, where
`available_at` is 4:30 p.m. ET on the release day.

## Code

| File | Status | Role |
|---|---|---|
| [`rag/table_store.py`](../../src/baa10y_forecasting/rag/table_store.py) | new | Read API: [`TableStore`](../../src/baa10y_forecasting/rag/table_store.py#L48) |
| [`rag/build_table_store.py`](../../src/baa10y_forecasting/rag/build_table_store.py) | new | [`main`](../../src/baa10y_forecasting/rag/build_table_store.py#L76): parses filings in parallel and writes the store. Incremental, then cross-checks against the Phase A series |
| [`tests/test_table_store.py`](../../tests/test_table_store.py) | new | Parser and lookup tests |

`TableStore` methods:

- [`catalog(as_of, table_key)`](../../src/baa10y_forecasting/rag/table_store.py#L90): one row per distinct line visible at `as_of`, with first and last release, the number of filings, and the last value.
- [`find_lines(text, as_of, table_key, limit)`](../../src/baa10y_forecasting/rag/table_store.py#L130): lines whose path contains every given word.
- [`series(label | path, table_key, table_title, column, as_of)`](../../src/baa10y_forecasting/rag/table_store.py#L149): the weekly values of one line.
  - It accepts a list of label aliases, because wording changes across eras.
  - It raises `AmbiguousLineError` if a filing has more than one matching line.
- [`snapshot(release_date, table_key)`](../../src/baa10y_forecasting/rag/table_store.py#L203): every line of one filing.
- [`describe_line(table_key, path)`](../../src/baa10y_forecasting/rag/table_store.py#L244): the text indexed in box 6 for each line, for example "H.4.1 table line: Factors Affecting Reserve Balances > Loans > …".

## Inputs and outputs

- **Reads:** `h41_pdfs/` via `table_extraction.parse_filing_tables` (box 3).
- **Writes:** `data/h41_rag/table_store/`:
  - `table_lines.parquet`: one row per printed line per filing (`source_file`, `release_date`, `timestamp`, `available_at`, `table_key`, `table_title`, `label`, `path`, `columns`, `values`, `value` (the primary column), `parse_ok`, `raw`, …);
  - `filings.parquet`: one row per filing, with the number of lines parsed and any read error.

## Run it

```
.venv/Scripts/python.exe src/baa10y_forecasting/rag/build_table_store.py [--rebuild] [--limit N] [--workers N]
```

Run it from `implementations/BAA10Y_forecasting/`, in the nested venv. Run it **before** box 6, so the
line labels get indexed.

## Tests

`test_series_is_leak_safe_and_accepts_label_aliases` and `test_ambiguous_label_must_be_resolved_by_path` check the lookups. The parser tests are listed under box 3.

## Numbers today

- 200,078 lines from 1,348 readable filings.
- 94% of the lines have usable numbers. Pre-2009 per-Reserve-Bank rows don't add up, so they are kept as labels only.
