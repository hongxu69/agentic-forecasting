# Box 3: Structured extraction

**In the diagram:** "regex table parsing", `structured_extraction.py`.
**Feeds:**

- box 12 (Numerical features): the three hand-picked series, along the left-hand arrow;
- box 5 (Table store): every table line.

## What it does

It reads the **numbers** out of each H.4.1 filing. Two parsers share this box:

| Parser | Status | Keeps | Used by |
|---|---|---|---|
| [`rag/structured_extraction.py`](../../src/baa10y_forecasting/rag/structured_extraction.py) | existing (Phase A) | Three quantities from Table 1: reserve balances, securities held outright, and the sum of non-routine facility lines | `build_structured_series.py` (box 12) |
| [`rag/table_extraction.py`](../../src/baa10y_forecasting/rag/table_extraction.py) | **new** (Phase D) | **Every** numeric line of **every** table, with parent rows and all columns | `build_table_store.py` (box 5) |

The new parser exists so that new signals can come from any line item without the PDFs being
read again. The discovery agent (box 11) picks the line; box 12 builds it.

## How `table_extraction.py` works

1. [`read_pdf_lines(pdf_path)`](../../src/baa10y_forecasting/rag/table_extraction.py#L423) reads the positioned text lines of each page with pdfplumber.
2. [`parse_page_lines(pages)`](../../src/baa10y_forecasting/rag/table_extraction.py#L386) is a pure function. It:
   - finds each table title and maps it to a stable `table_key` with `table_key_for`. Table *numbers* change across eras; titles don't. For example, the consolidated statement is table 2 in 2005 and table 5 in 2025.
   - splits each row into its label and trailing numbers with `split_label_values`, then converts the numbers with `parse_values`. "Not applicable" markers become `None`.
   - rejoins wrapped labels, removes footnote markers with `clean_label`, and recovers parent rows from indentation. The result is a path such as `Deposits > U.S. Treasury, General Account`.
   - names the columns where the layout is known (`week_avg`, `chg_prev_week`, `chg_year_ago`, `wednesday`, maturity buckets) with `columns_for`.
   - trusts a per-Reserve-Bank row only if its 12 banks add up to the total (`banks_add_up`).
3. [`parse_filing_tables(pdf_path)`](../../src/baa10y_forecasting/rag/table_extraction.py#L430) runs steps 1 and 2 and returns a list of `TableLine` objects.

## Inputs and outputs

- **Reads:** `h41_pdfs/h41_YYYYMMDD.pdf` (box 1).
- **Returns:** `TableLine` rows in memory, stored by box 5. `structured_extraction.py` returns an `H41Table1`, which `build_structured_series.py` writes to parquet.

## Tests

In [`tests/test_table_store.py`](../../tests/test_table_store.py):

- `test_rows_keep_every_column_and_rejoin_wrapped_labels`;
- `test_per_bank_rows_need_thirteen_columns_that_add_up`;
- `test_2000_layout_totals_and_not_applicable_markers`.

## More detail

- Feature cards for the three Phase A series: [`../feature_docs/`](../feature_docs/).
- Build commands: [`../running_the_pipeline.md`](../running_the_pipeline.md), Phases A and D.
