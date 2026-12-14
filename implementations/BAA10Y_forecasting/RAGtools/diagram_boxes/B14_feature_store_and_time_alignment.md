# Box 14: Feature store and time alignment

**In the diagram:** "`data/h41_rag/*.parquet`; `data.py`: publication date, 1-day lag".
**Fed by:** box 12 (Numerical features) and box 13 (Theme scoring and narrative series).
**Feeds:** box 15 (Signal validation gate) and box 16 (Forecasting and evaluation).

## What it does

It makes every H.4.1 series, hand-picked or discovered, usable as a covariate under **one** timing rule:

1. A series' `timestamp` is the statement Wednesday.
2. The filing is released the **next business day** (Thursday, 4:30 p.m. ET), so `released_at = timestamp + 1 business day`.
3. The weekly value is expanded to business days from its release.
4. Then it is **lagged one more business day**, so a forecast made on the release day never sees that day's filing.

The series id gets the suffix `_l1b` to mark the lag.

Discovered signals join automatically: whatever box 12 or 13 wrote to `signals/manifest.json`
becomes an **opt-in** covariate with the id `signal_<name>_l1b`.

## Code

| File | Status | Role |
|---|---|---|
| [`data.py`](../../data.py) | changed | See the list below |
| [`rag/paths.py`](../../src/baa10y_forecasting/rag/paths.py) | changed | `h41_rag_output_dir()`, `signals_dir()`, `signal_specs_dir()`, `table_store_dir()` and `vector_index_dir()`: one place for every output folder, all under `data/h41_rag/` |
| [`rag/signal_specs.py`](../../src/baa10y_forecasting/rag/signal_specs.py) | new | `series_id_for(name)` returns `signal_<name>_l1b` |

What `data.py` provides for this box:

- `discovered_signal_specs(h41_rag_dir)` reads `signals/manifest.json` and returns entries in the same form as `H41_RAG_SERIES_SPECS`. It returns `{}` when nothing has been built.
- `build_baa10y_multivariate_service` now loads `H41_RAG_SERIES_SPECS` plus the discovered signals.
- `_build_h41_rag_feature` applies the timing rule above to both kinds.

## Inputs and outputs

- **Reads:** under `data/h41_rag/`:
  - the Phase A and Phase B parquet files;
  - `signals/signal_<name>.parquet` and `signals/manifest.json`.
- **Provides:** covariates in the forecasting `DataService`. Request one by passing its id in `covariate_series_ids`, for example `["vix_level_l1b", "signal_pdcf_usage_l1b"]`.

## Use it

```python
from data import build_baa10y_multivariate_service, discovered_signal_specs

print(list(discovered_signal_specs()))   # what has been built
service = build_baa10y_multivariate_service(covariate_series_ids=["vix_level_l1b", "signal_pdcf_usage_l1b"])
```

`signal_pdcf_usage_l1b` is one of the hand-written test specs. Replace it with any id from the first line.

## Notes

- `data/` is gitignored. Never commit the parquet files.
