# How to run the H.4.1 RAG pipeline and produce the `.parquet` outputs

This is an operational runbook — how to actually execute the pipeline described
in `feature_docs/*.md`, `config_design.md`, and `chunking_design.md`. Read those
first for *why* the features are defined the way they are; this doc is only
about *running* the code that implements them.

To find the code behind a box of the architecture diagram, see
[`diagram_boxes/`](diagram_boxes/README.md). It has one description file per numbered box, and the
diagram itself as a PDF.

## What this produces

Nine covariate series, as ten parquet files, under `data/h41_rag/` (repo root):

| File | Feature | Built by |
|---|---|---|
| `ReserveBalancesLevel.parquet` | `reserve_balances_level_l1b` | Phase A |
| `SecuritiesHeldOutrightLevel.parquet` | (audit copy — `QTIntensity`'s raw input, not itself registered as a covariate) | Phase A |
| `QTIntensity.parquet` | `qt_intensity_l1b` | Phase A |
| `FacilityStress.parquet` | `facility_stress_l1b` | Phase A |
| `CreditStressNarrativeScore_median.parquet` / `_max.parquet` | `credit_stress_narrative_median_l1b` / `_max_l1b` | Phase B |
| `LiquidityNarrativeScore_median.parquet` / `_max.parquet` | `liquidity_narrative_median_l1b` / `_max_l1b` | Phase B |
| `InterventionNarrativeScore_median.parquet` / `_max.parquet` | `intervention_narrative_median_l1b` / `_max_l1b` | Phase B |
| `_narrative_chunks_cache.parquet` | (intermediate cache, not a covariate) | Phase B |
| `vector_index/chroma/` | Chroma collection `h41_corpus_e5_base` (E5 vectors, cosine) | Phase C |
| `vector_index/chunks.parquet` | one row per distinct chunk: the BM25 corpus and hit metadata | Phase C |
| `vector_index/occurrences.parquet` | every (chunk, source file) pair, for "which releases carried this text" | Phase C |
| `table_store/table_lines.parquet` | every numeric line of every H.4.1 table, one row per line per filing | Phase D |
| `table_store/filings.parquet` | one row per filing: lines parsed, and the error if it could not be read | Phase D |
| `signal_specs/signal_specs_<cutoff>_<time>.json` | a discovery run: accepted spec set, screening diagnostics, every tool call | Phase E |
| `signals/signal_<name>.parquet`, `signals/manifest.json` | built discovered signals; `data.py` registers them as `signal_<name>_l1b` | Phase E |
| `signal_specs/gate_<cutoff>_<time>.json` / `.md` | validation-gate report: held-out CRPS lift, volatility lead, keep / drop / revise per signal | Phase E |

`FRBNYLoanCPFF` (`unstructured_numeric`) is not yet built — see `FRBNYLoanCPFF.md`.

Phases C and D are not covariates. Phase C is a searchable index of the
documents; Phase D is a table store holding every number printed in the
filings' tables. Together they are what an agent uses to find a candidate
signal (search the text, discover a table line) and then build it (read the
line's weekly values), always as of a forecast date.

Phase E is that agent: the signal-discovery agent proposes signal specs from
Phases C and D as of a cut-off, and `build_signal_series.py` turns approved
specs into covariate series. The validation gate then tests each signal on
dates after the cut-off and returns keep, drop or revise. Both are described
in full in `../signalDiscoveryAgentDesc.md`.

## The centerpiece files — where the actual logic lives

There isn't one single "core" file — the pipeline has two feature engines
(Phases A and B), sharing nothing but the corpus and the output convention,
plus a retrieval index (Phase C, described after them):

- **`src/baa10y_forecasting/rag/structured_extraction.py`** — the deterministic
  engine (Phase A). Table-line regex parsing of H.4.1's "Factors Affecting
  Reserve Balances" table, plus `FacilityStress`'s exclusion-based leaf-sum
  rule. No embeddings, no LLM calls, no RAG in the retrieval sense — this is
  the file to read to understand *how a number gets pulled off the page*.
- **`src/baa10y_forecasting/rag/narrative_scoring.py`** — the RAG engine's
  scoring core (Phase B). `keyword_freq` + BM25 + E5 embedding similarity,
  calibrated normalization with clipping, magnitude-only combination,
  median/max aggregation. This is the file to read to understand *how a
  chunk of prose becomes a 0-1 score*.
- **`src/baa10y_forecasting/rag/narrative_extraction.py`** — feeds Phase B:
  splits each filing's text into narrative/footnote chunks (by excluding
  table-row-shaped lines, not by positively classifying block types).
- **`src/baa10y_forecasting/rag/lexicons.py`** — not logic, but the single
  place all three narrative features' keyword lists and BM25/embedding
  queries are defined. Change the scoring *target* here, not in
  `narrative_scoring.py`.

Phase C, the retrieval index (productionized from `00_RagPrototype.ipynb`):

- **`src/baa10y_forecasting/rag/document_loaders.py`** — PDF, DOCX, PPTX,
  TXT/MD, HTML and audio (Whisper) into text, each with a release date
  (`file_date`, `YYYYMMDDHHMM`). The date comes from a "For release at …" or
  "… effective <date>" line, else from the file name. A date known only to the
  day is taken as 23:59, and one known only to the month as the month's last
  minute: an uncertain date leans late, so a document is never treated as
  public before it was.
- **`src/baa10y_forecasting/rag/semantic_chunking.py`** — section-header →
  whole-paragraph → sentence-safe chunking for non-H.4.1 documents. H.4.1
  filings keep `narrative_extraction.py`'s chunks.
- **`src/baa10y_forecasting/rag/corpus_index.py`** — the persisted Chroma
  collection plus `chunks.parquet` / `occurrences.parquet`. Identical text in
  one document family (H.4.1 reprints footnotes for years) is stored once and
  dated by its **first** appearance, which is leak-safe and keeps one
  boilerplate paragraph from filling every top-k. Chunk ids are content hashes,
  so re-runs embed only new text.
- **`src/baa10y_forecasting/rag/hybrid_retriever.py`** — `HybridRetriever.search(query, k, date_before, date_after, doc_families)`.
  It combines vector and BM25 rankings with weighted reciprocal-rank fusion
  (0.5 / 0.5). **The date filter applies to both**: BM25 is built over eligible
  chunks only, so later documents can't be returned or shape its term weights.
  This fixes a leak in the prototype, which filtered only the vector side.
  Each result carries a `confidence` (mean cosine similarity of the top 3
  vector hits) and `needs_web_search` (confidence below 0.80).

Phase D, the table store:

- **`src/baa10y_forecasting/rag/table_extraction.py`** — every numeric line of
  every table, not just the three Phase A reads. Tables are found by content
  (a title followed by "Millions of dollars") and given a stable `table_key`
  (`factors_affecting_reserves`, `memorandum_items`, `maturity_distribution`,
  `consolidated_condition`, `condition_by_bank`, `fr_notes_collateral`,
  `mbs_supplement`, `facility_llc`), because table *numbers* change across
  eras. Each row keeps its label (wrapped lines rejoined, footnote markers
  removed), its `Parent > Child` path recovered from indentation, and all of
  its numbers, with column names where the layout is known (`week_avg`,
  `chg_prev_week`, `chg_year_ago`, `wednesday`; `total` plus the twelve Reserve
  Banks; maturity buckets). A row whose numbers can't be trusted keeps its
  label but gets `parse_ok = False`. For the per-Reserve-Bank table that means
  the twelve banks must add up to the total.
- **`src/baa10y_forecasting/rag/table_store.py`** — `TableStore` with
  `catalog(as_of)` (every line visible at a date, with first/last appearance
  and latest value), `find_lines(text, as_of)`, `series(label | path,
  table_key, column, as_of)` and `snapshot(release_date)`. Every lookup is
  leak-safe: a filing is visible from its publication time (`available_at`,
  4:30 p.m. Eastern on the release date). `series` takes a list of label
  aliases because wording drifts across eras, and raises `AmbiguousLineError`
  when a label matches two lines in one filing ("Foreign official" sits under
  both repurchase agreements and deposits), so pass `path=` instead.

Phase C also indexes the table store's line labels (family `h41_table`, dated
by first appearance), so the hybrid retriever can answer "which lines measure
emergency lending?". The numbers themselves stay in the table store.

The `build_*.py` files below are orchestration/entry-points — thin glue
that loops over the corpus and calls into the two engines above. They are
what you actually run, but not where the interesting logic lives.

## Prerequisites

1. **Use the nested venv, not the root one.** This pipeline's dependencies
   (`pdfplumber`, `chromadb`, `sentence-transformers`, `pandas`, `pyarrow`,
   `rank-bm25`) live in `implementations/BAA10Y_forecasting/.venv` — a
   **separate** environment from the repo-root `.venv` that
   `01_BAA10Y_multivariate_backtest.ipynb`/`data.py` use. Running these
   scripts with the wrong interpreter fails on missing imports.
   - Windows: `implementations\BAA10Y_forecasting\.venv\Scripts\python.exe`
   - Linux/Coder: `implementations/BAA10Y_forecasting/.venv/bin/python`
2. **`h41_pdfs/` must exist at the repo root** with the weekly H.4.1 PDFs
   (`h41_YYYYMMDD.pdf`). This pipeline only reads from it, never writes to it.
3. **The E5 embedding model should already be cached locally** (from
   `00_RagPrototype.ipynb`'s earlier work), under
   `~/.cache/huggingface/hub/models--intfloat--e5-base`. `build_narrative_series.py`
   forces `HF_HUB_OFFLINE=1` itself, so it never attempts a network call — it
   will fail fast if that cache doesn't exist yet. If you're setting this up
   on a machine that's never run the E5 model before, you'll need one
   successful *online* load first, which on this network requires either a
   working proxy cert or the corporate-proxy workaround below.
4. **Corporate-proxy TLS note**: if any dependency needs installing fresh
   (`uv add ...`), this network's proxy intercepts TLS and breaks the default
   cert check. Add `--system-certs` to the `uv` command (or set
   `UV_NATIVE_TLS=1` once, persistently, per-user).

## Running it

Both phases are independent — run in either order, or in parallel. Each is a
plain script, not a notebook; run from any working directory, using the
nested venv's interpreter. Each processes all 1,376 filings and takes real
wall-clock time — Phase A is fast (pure text parsing, ~a few minutes), Phase
B is slow (embeds ~96,000 chunks, expect considerably longer). Both print
progress every 200 filings, so a long silence isn't necessarily a hang.

**Phase A — structured features:**
```
<repo>/implementations/BAA10Y_forecasting/.venv/Scripts/python.exe ^
  <repo>/implementations/BAA10Y_forecasting/src/baa10y_forecasting/rag/build_structured_series.py
```

**Phase B — narrative-score features:**
```
<repo>/implementations/BAA10Y_forecasting/.venv/Scripts/python.exe ^
  <repo>/implementations/BAA10Y_forecasting/src/baa10y_forecasting/rag/build_narrative_series.py
```

Both scripts resolve the repo root and the `data/h41_rag/` output directory
themselves (see `paths.py`) — nothing to configure, no arguments to pass.

**Phase D — table store** (independent of the others; run it before Phase C
so the line labels get indexed):
```
<repo>/implementations/BAA10Y_forecasting/.venv/Scripts/python.exe ^
  <repo>/implementations/BAA10Y_forecasting/src/baa10y_forecasting/rag/build_table_store.py
```
Options: `--rebuild`, `--limit N` (first N filings), `--workers N` (parallel
PDF parsing; default is all cores but one), `--store-dir DIR`. Without
`--rebuild` it parses only filings not yet in the store. At the end it
cross-checks reserve balances and securities held outright against the Phase
A parquet files.

Reading it, from Python in the nested venv:
```python
from baa10y_forecasting.rag.table_store import TableStore

store = TableStore()
store.find_lines("commercial paper", as_of="2008-12-31")  # which lines exist, since when
store.series(
    ["Net portfolio holdings of Commercial Paper Funding Facility LLC",
     "Net portfolio holdings of Commercial Paper Funding Facility II LLC"],
    column="wednesday", as_of="2009-06-30",
)                                                          # timestamp, release_date, available_at, value, path
store.series(path="Deposits with F.R. Banks, other than reserve balances > U.S. Treasury, General Account")
```

**Phase C — retrieval index** (run after Phase B, whose chunk cache it reuses;
without the cache it extracts the chunks itself):
```
<repo>/implementations/BAA10Y_forecasting/.venv/Scripts/python.exe ^
  <repo>/implementations/BAA10Y_forecasting/src/baa10y_forecasting/rag/build_vector_index.py
```
It also indexes every supported file in `implementations/BAA10Y_forecasting/unstructured_data/`.
Options: `--rebuild` (start from an empty index), `--h41-limit N` (first N
filings only, for a quick smoke run), `--skip-h41`, `--skip-extra`,
`--skip-table-lines`, `--extra-dir DIR`, `--index-dir DIR`. Without `--rebuild` a run is incremental:
it embeds only text not already indexed, so adding a week of filings is quick.

Searching it, from Python in the nested venv:
```python
from baa10y_forecasting.rag.corpus_index import CorpusIndex
from baa10y_forecasting.rag.hybrid_retriever import HybridRetriever
from baa10y_forecasting.rag.paths import vector_index_dir

retriever = HybridRetriever(CorpusIndex(vector_index_dir()))
result = retriever.search("commercial paper funding facility", k=5, date_before="2008-12-31")
result.to_frame()            # hits, with file_date, source_file, vector and BM25 ranks
result.needs_web_search      # True when the corpus has nothing close
```
For a forecast made at `as_of`, always pass `date_before=as_of`.

**Phase E — signal discovery** (after C and D; needs the Vector proxy
credentials). The agent runs in the repo-root environment and starts its own
worker in this one; see `../signalDiscoveryAgentDesc.md` §7. To build a
reviewed spec set into series:
```
<repo>/implementations/BAA10Y_forecasting/.venv/Scripts/python.exe ^
  <repo>/implementations/BAA10Y_forecasting/src/baa10y_forecasting/rag/build_signal_series.py --specs <spec set JSON>
```
Then validate them out of sample (repo-root environment, from
`implementations/BAA10Y_forecasting/`; it builds any missing signal itself):
```
../../.venv/Scripts/python.exe -m signal_agent.validation_gate --specs <run record or spec set JSON>
```

**Tests** (the nested venv needs `pytest`: `uv pip install --python .venv/Scripts/python.exe pytest`):
```
cd <repo>/implementations/BAA10Y_forecasting/tests
../.venv/Scripts/python.exe -m pytest
```
Run them from `tests/`. Its `pytest.ini` stops pytest from importing the parent
`BAA10Y_forecasting` package, which needs the repo-root environment.
`test_validation_gate.py` needs `aieng.forecasting`, so it is skipped there; run
it in the repo-root environment from `implementations/BAA10Y_forecasting/`:
```
PYTHONPATH=. ../../.venv/Scripts/python.exe -m pytest tests/test_validation_gate.py
```

## What success looks like

Phase A, printed at the end:
```
Parsed 1376 filings successfully, 0 failed.
Wrote parquet files to <repo>/data/h41_rag:
  ReserveBalancesLevel.parquet: 1348 rows, 2000-04-19 to 2026-08-26
  SecuritiesHeldOutrightLevel.parquet: 1348 rows, ...
  QTIntensity.parquet: 1347 rows, ...
  FacilityStress.parquet: 1348 rows, ...
```
The 28-filing gap (1376 → 1348) is expected — see "Known limitations" below,
not a bug to chase.

Phase B, printed at the end (one block per feature):
```
Extracted 96188 narrative chunks from 1376 filings.
=== CreditStressNarrativeScore ===
  wrote CreditStressNarrativeScore_median.parquet / _max.parquet: 1376 rows, ...
=== LiquidityNarrativeScore ===
  ...
=== InterventionNarrativeScore ===
  ...
```

Phase D, printed at the end (about 10 minutes on 11 workers; a re-run with no
new filings takes seconds):
```
Done in 611s: 200078 table lines from 1376 filings (94.2% with usable numbers); 28 filings gave no lines.
Cross-check against Phase A:
  ReserveBalancesLevel.parquet: ... 1348/1348 shared weeks agree
  SecuritiesHeldOutrightLevel.parquet: ... 1067/1348 shared weeks agree; e.g. disagreement at 2002-12-18
```
The 28 empty filings are the Feb–Aug 2001 PDFs with no extractable text (see
below). The securities-held-outright disagreements are a Phase A issue, not a
table-store one: see "Known limitations".

Phase C, printed at the end (a full build embeds about 17,100 chunks; a
re-run with nothing new embeds 0 and takes seconds):
```
Done: embedded 17112 new chunks; collection now holds 17112 distinct chunks (87339 occurrences).
fomc          12
h41        16623
h41_table    477
Date range: 200004201630 to 202608271630; undated chunks: 0
```
The 96,188 H.4.1 chunk copies collapse to about 16,600 distinct texts: most of
each filing reprints earlier weeks.

## Known limitations (expected, not bugs)

- **Phase A's `SecuritiesHeldOutrightLevel` mixes two columns for Dec 2002 – Jun 2008
  (281 weeks).** `parse_h41_filing` merges Table 1 with the following page and
  lets the later page win. In that era the following page is the consolidated
  statement, whose "Securities held outright" line is the Wednesday level, so
  those weeks hold the Wednesday level while all other weeks hold the weekly
  average. `QTIntensity` inherits this. The table store reads Table 1 in every
  era: `TableStore().series(["securities held outright", "bought outright-system account"], column="week_avg")`.
  Reserve balances are unaffected (all 1,348 weeks agree).
- **Per-Reserve-Bank rows before about 2009 have no numbers in the table store**
  (`parse_ok = False`, about 11,600 rows). Those PDFs print digits with stray
  spaces ("11,04 8 53 5"), which can't be split into columns. The labels are
  kept, and the system-wide totals are in the other tables.
- **Parent paths are approximate in the oldest layouts** (2000–2002 and parts of
  2009), where indentation is inconsistent, and a few wrapped labels split into
  a heading and a child ("Money market instruments held by > Funding Facility").
  Look values up by `label` with aliases rather than by full `path` when a
  series spans eras.
- **Labels change across eras.** `series()` returns only the filings whose
  label matches, so pass every known wording (`find_lines` and `catalog` show
  them, with first and last appearance).

- **The 0.80 web-search threshold has a thin margin.** On the full index,
  questions the corpus answers scored 0.80–0.88 and unrelated ones
  0.68–0.79 (E5 never scores unrelated text near 0). Recalibrate after
  changing the embedding model or adding a very different document family.
- **Some small-value table rows reach the narrative chunks** (e.g.
  "Reverse repurchase agreements – triparty (4) 0 0 0 0"): rows without a
  comma-grouped or signed number pass `narrative_extraction.py`'s filter.
  They are searchable noise in Phase C as well as Phase B.
- **A document with no recoverable date is excluded from every date-filtered
  search.** `build_vector_index.py` prints a NOTE for each one; put the date
  in the file name (`..._YYYYMMDD.pdf`) to include it.
- **Audio needs a Whisper model download** on first use; the H.4.1 and FOMC
  corpus has no audio.

- **28 filings (Feb-Aug 2001) are silently dropped from all four Phase-A
  series and from the Phase D table store.** Those specific source PDFs use a broken font encoding pdfplumber
  can't recover text from — a defect in the source files, not the parser.
  See `FacilityStress.md`'s "Corpus coverage limitation" section.
- **`InterventionNarrativeScore_max` runs elevated for years after a real
  intervention**, not just during it — stale boilerplate describing old
  facilities gets reprinted verbatim for years. See
  `InterventionNarrativeScore.md`'s "Confirmed limitation" section.
- **`CreditStressNarrativeScore`'s validation surfaced a false-positive risk**
  (its top-scoring chunk in a small sample was generic MBS boilerplate, not
  real credit-stress content) — usable, but trust it less than
  `LiquidityNarrativeScore`, which validated cleanly.

## After running

Output lands in `data/h41_rag/`, already gitignored (not committed). To make
these series usable by the forecasting notebooks, see `data.py`'s
`H41_RAG_SERIES_SPECS`/`H41_RAG_OPTIONAL_COVARIATE_SERIES_IDS` — already wired
in on this branch; if copying the `.parquet` files to another checkout, that
wiring needs porting too (see that branch's own notes, not covered here).
