# Box 12: Numerical features

**In the diagram:** "3 hand-picked series + discovered signals", "`build_signal_series.py`: specs to parquet".
**Fed by:**

- box 3 (Structured extraction): the hand-picked series;
- box 11, "table-line specs".

**Feeds:** box 14 (Feature store and time alignment).

## What it does

It turns numbers from the filings into weekly series, deterministically. There are two kinds:

1. **Hand-picked (Phase A, existing).** `build_structured_series.py` writes:
   - reserve balances;
   - QT intensity (−1 × the weekly change in securities held outright);
   - facility stress (the sum of the non-routine Table 1 lines).
2. **Discovered (new).** For each spec from box 11 with a `table_line` source:
   - [`SignalBuilder`](../../src/baa10y_forecasting/rag/signal_builder.py#L43) reads the line from the table store (box 5), using every alias in `labels`;
   - with `missing_as_zero`, weeks where the line is not printed (for example, before a facility existed) become 0;
   - it then applies the spec's transform.

Each raw value uses only its own filing, and every transform looks only backwards. So
`build(spec, as_of=t)` returns exactly the leading part of the full series: no value depends on
anything published later.

## Code

| File | Status | Role |
|---|---|---|
| [`rag/signal_builder.py`](../../src/baa10y_forecasting/rag/signal_builder.py) | new | See the list below |
| [`rag/build_signal_series.py`](../../src/baa10y_forecasting/rag/build_signal_series.py) | new | [`load_spec_set(path)`](../../src/baa10y_forecasting/rag/build_signal_series.py#L44) accepts a bare spec set or a discovery-run record. [`build_signals(spec_set, out_dir, builder, source)`](../../src/baa10y_forecasting/rag/build_signal_series.py#L50) writes the parquet files and the manifest |
| [`rag/build_structured_series.py`](../../src/baa10y_forecasting/rag/build_structured_series.py) | existing | Phase A series |
| [`tests/test_signal_builder.py`](../../tests/test_signal_builder.py) | new | Builder tests |

What `signal_builder.py` provides:

- [`raw_series(source, as_of)`](../../src/baa10y_forecasting/rag/signal_builder.py#L96) gives one raw value per filing.
- [`build(spec, as_of)`](../../src/baa10y_forecasting/rag/signal_builder.py#L168) is the raw series with the transform applied.
- [`diagnose(spec, cutoff)`](../../src/baa10y_forecasting/rag/signal_builder.py#L176) is the in-sample screen the agent sees through `check_signal`. It reports weeks, share non-zero, quantiles, and the rank correlation with the 5- and 21-day BAA10Y moves up to the cut-off.
- [`apply_transform(values, transform)`](../../src/baa10y_forecasting/rag/signal_builder.py#L214) supports `level`, `diff`, `pct_change`, `log_level` (signed log1p), `zscore_52w` (needs at least 26 weeks) and `active_indicator`.

The same builder also handles the text sources. Those are described under box 13.

## Inputs and outputs

- **Reads:**
  - a spec-set JSON, or a run record from box 11;
  - `data/h41_rag/table_store/`;
  - `data/fred/BAA10Y.parquet`, for diagnostics only.
- **Writes:** `data/h41_rag/signals/`:
  - `signal_<name>.parquet`, with `timestamp` (statement Wednesday) and `value`;
  - `manifest.json`, one entry per series id `signal_<name>_l1b`, with its description, units and the spec it came from.

## Run it

Run in the nested venv, from `implementations/BAA10Y_forecasting/`:

```
.venv/Scripts/python.exe src/baa10y_forecasting/rag/build_signal_series.py --specs <spec set or run record JSON> [--clear]
```

The validation gate (box 15) runs this by itself for any signal that is missing or stale.

## Tests

- `test_transforms_only_look_backwards` (each transform);
- `test_facility_line_is_zero_before_it_exists_and_respects_as_of`.
