# Signal-discovery agent

The signal-discovery agent decides which information in the Federal Reserve's weekly H.4.1 release
(and in FOMC statements) should become a **regime signal** for BAA10Y forecasting, and how to turn it
into a weekly series. It writes those decisions down as **signal specs**. It never produces the numbers:
deterministic code builds each spec into a series, and the forecasting stack uses that series as an
ordinary covariate.

The forecasting agents (starter, analyst, adaptive) *use* covariates. This agent *designs* new ones.

## 1. Where it sits in the whole process

```
 H.4.1 PDFs ─┬─ Phase A  structured_extraction ─────────────► 3 hand-picked table series ─┐
 (1,376 wks) ├─ Phase B  narrative chunks + theme scoring ──► 6 narrative-score series ───┤
             ├─ Phase C  vector DB (Chroma + BM25) ─────┐                                  │
 FOMC docs ──┘  Phase D  table store (every table line) ┤                                  │
                                                        ▼                                  │
                     ┌──────── Phase E  signal discovery ────────┐                         │
  cut-off date ────► │ agent (LLM) + 5 tools bound to the cut-off │──► spec set (JSON)      │
                     └────────────────────────────────────────────┘          │             │
                                                                              ▼             │
                                  build_signal_series.py (deterministic) ─► signals/*.parquet
                                                                              │             │
                                                                              ▼             ▼
                                      data.py: release-day timing + 1-business-day lag ─► covariates
                                                                              │
                                                                              ▼
                          backtests / forecasting agents       validation gate (held-out CRPS + vol lead)
                                                                              │
                                    keep ─► covariate panel    revise / drop ─► feedback to the next discovery round
```

Phases A to D are built and documented in `RAGtools/running_the_pipeline.md`. Phase E is this agent.
`RAGtools/diagram_boxes/` maps each numbered box of the architecture diagram to its code. Boxes 10–15 are
the parts described here.
The validation gate (§9) tests each built signal on dates after the discovery cut-off and returns keep,
drop or revise; its report can be fed to the next discovery round.

## 2. Design in one paragraph

**The agent designs and code computes.** The LLM reads documents and table lines, and decides *what* to
measure and *why*. Python measures it, the same way every week, so a series is reproducible and leak-safe
by construction. The alternative, an LLM reading every week's filing and producing a number, would be
costly, non-reproducible, and would leak, because a model reading a 2007 filing knows what happened in 2008.

## 3. Structure

The agent runs in the repo-root environment (Google ADK, `aieng`). The vector DB, table store and E5
model need the BAA10Y environment (`implementations/BAA10Y_forecasting/.venv`). Rather than installing
either stack into the other, the agent's tools talk to a worker process started with the BAA10Y
interpreter, one JSON line per call.

| Part | File | Environment | Role |
|---|---|---|---|
| Agent | `signal_agent/agent.py` | root | Instruction, task brief, `AgentConfig`, `run_signal_discovery()` |
| Tools | `signal_agent/tools.py` | root | Five functions bound to the cut-off; validate specs; log every call |
| Worker client | `signal_agent/rag_client.py` | root | Starts and talks to the worker; serializes calls |
| Worker | `src/baa10y_forecasting/rag/tool_server.py` | BAA10Y | Serves search, table lookups and spec checks |
| Spec schema | `src/baa10y_forecasting/rag/signal_specs.py` | both (Pydantic only) | The contract between agent and builder |
| Builder | `src/baa10y_forecasting/rag/signal_builder.py` | BAA10Y | Spec → weekly series; screening diagnostics |
| Build script | `src/baa10y_forecasting/rag/build_signal_series.py` | BAA10Y | Spec set → `data/h41_rag/signals/` + manifest |
| Registration | `data.py::discovered_signal_specs` | root | Built signals become opt-in covariates `signal_<name>_l1b` |
| Validation gate | `signal_agent/validation_gate.py` | root | Held-out CRPS lift and volatility lead → keep / drop / revise |
| Gate forecaster | `predictors/location_scale.py` | root | Fast heteroscedastic ridge model the gate refits at every origin |

The agent is built with the library's `build_adk_agent(AgentConfig(...))`, like the other BAA10Y agents.
It has no web search and no code sandbox, only its five tools. Its default model is `ADVANCED_MODEL`
(`gemini-3.5-flash`): discovery is an infrequent, multi-step research run, where the extra capability is
worth more than the cost. Pass `model=LITE_MODEL` for cheaper trial runs.

## 4. The five tools

Every tool passes the run's cut-off to the worker; none takes a date argument.

| Tool | What it returns |
|---|---|
| `search_filings(query, families, k)` | Hybrid (vector + BM25) passages from H.4.1 text (`h41`), FOMC statements (`fomc`) or table-line names (`h41_table`), with publication time and a confidence score |
| `find_table_lines(words, table_key)` | Table lines whose path contains the words: first and last appearance, number of filings, latest value, columns |
| `inspect_table_line(table_key, labels, ...)` | One line's history: matched paths, min and max with dates, year-end values |
| `check_signal(spec_json)` | Validates a spec, builds it up to the cut-off, and screens it (below) |
| `submit_signal_specs(specs_json)` | Validates the final set; rejects a wrong cut-off, late evidence, or a signal with no data before the cut-off |

`check_signal`'s screen uses only weeks whose forward window ends by the cut-off. For 5- and 21-business-day
horizons it reports the rank correlation of the signal with the later BAA10Y change (multiplied by the
expected sign) and with the change's absolute size. It is a sanity check (is the series alive, is its sign
plausible), not evidence of skill: windows overlap, and the agent sees many candidates.

## 5. The signal spec

A spec says where the information lives, how to make it weekly, and why it should matter.

| Field | Meaning |
|---|---|
| `name` | snake_case; the covariate becomes `signal_<name>_l1b` |
| `description`, `hypothesis` | What it measures, and the mechanism linking it to credit-regime shifts |
| `regime_link` | `credit_stress`, `funding_stress`, `liquidity_provision`, `policy_stance` or `other` |
| `expected_sign` | `+1` if a higher value should come with BAA10Y widening or higher spread volatility |
| `source` | One of three kinds (below) |
| `transform` | `level`, `diff`, `pct_change`, `log_level`, `zscore_52w`, `active_indicator`; all look only backwards |
| `evidence` | 1–5 passages or lines the agent saw, each published before the cut-off (enforced) |

Source kinds:

- **`table_line`**: a line from the table store. `labels` lists every wording across eras ("Primary dealer
  credit facility" in 2008, "Primary dealer and other broker-dealer credit" later). `missing_as_zero`
  treats weeks without the line as 0, which is right for facilities that did not exist yet.
- **`text_similarity`**: E5 cosine similarity between a query and each filing's own narrative chunks
  (best chunk, or mean of the best three).
- **`keyword_count`**: how many of each filing's chunks mention any keyword.

At most six specs per set: every extra candidate raises the chance that one looks good by luck.

Example (one spec):

```json
{
  "name": "pdcf_usage",
  "description": "Primary dealer credit outstanding",
  "hypothesis": "Fed lending to dealers signals dealer funding stress that widens credit spreads.",
  "regime_link": "funding_stress",
  "expected_sign": 1,
  "source": {"kind": "table_line", "table_key": "factors_affecting_reserves",
             "labels": ["Primary dealer and other broker-dealer credit", "Primary dealer credit facility"],
             "missing_as_zero": true},
  "transform": "log_level",
  "units": "log millions of dollars",
  "evidence": [{"source_file": "h41_20080320.pdf", "file_date": 200803201630,
                "excerpt": "Primary Dealer Credit Facility"}]
}
```

## 6. One run, step by step

1. `run_signal_discovery(cutoff)` starts the worker, builds the agent and sends the task brief: the
   cut-off, the target and horizons, the covariates that already exist (so it proposes complements), the
   spec schema and the six-spec cap.
2. The agent searches the text for mechanisms (dealer funding, money-fund strain, discount-window use,
   new facilities), finds and inspects table lines, drafts specs and runs `check_signal` on each.
3. It submits the set. A rejected submission returns the errors, and the agent fixes and resubmits. If it
   stops without an accepted set, it gets one reminder, then the run fails.
4. The run writes `data/h41_rag/signal_specs/signal_specs_<cutoff>_<time>.json`. The file holds the spec
   set, the screening diagnostics, every tool call and the agent's final message, so a reviewer can see
   what it looked at.
5. A person reviews the specs: plausible mechanism, sensible aliases, evidence that supports the claim.
6. `build_signal_series.py` builds the approved specs over the full history.
7. The validation gate tests them on dates after the cut-off (§9). Kept signals join backtests as
   `signal_<name>_l1b`, like any other covariate; the gate report can seed a second discovery round.

## 7. How to run it

Prerequisites: Phases C and D built (`build_vector_index.py`, `build_table_store.py`); the FRED cache
(`data/fred/BAA10Y.parquet`); the Vector proxy variables `OPENAI_BASE_URL` and `OPENAI_API_KEY`.

**Discovery** (repo-root environment, run from `implementations/BAA10Y_forecasting/` so `data.py`'s
imports resolve, as in the notebooks):

```python
from BAA10Y_forecasting.signal_agent import run_signal_discovery

result = await run_signal_discovery("2014-12-31")     # in a notebook; asyncio.run(...) in a script
result.spec_set.specs                                  # the accepted specs
result.path                                            # the run record (JSON)
```

**Build** the reviewed spec set (BAA10Y environment):

```
.venv/Scripts/python.exe src/baa10y_forecasting/rag/build_signal_series.py --specs <run record or spec-set JSON> [--clear]
```

**Use** the signals (repo-root environment):

```python
from BAA10Y_forecasting.data import build_baa10y_multivariate_service, discovered_signal_specs

list(discovered_signal_specs())                        # e.g. ['signal_pdcf_usage_l1b', ...]
svc = build_baa10y_multivariate_service(covariate_series_ids=[..., "signal_pdcf_usage_l1b"])
```

Built signals are opt-in: nothing changes for a backtest that does not request them.

**Validate** (repo-root environment, from `implementations/BAA10Y_forecasting/`; builds any missing
signal first through the BAA10Y interpreter):

```
../../.venv/Scripts/python.exe -m signal_agent.validation_gate --specs <run record> [--window-end 2019-12-31]
```

**Second round** with the gate's verdicts as feedback:

```python
result = await run_signal_discovery("2014-12-31", gate_report=Path(".../gate_2014-12-31_<time>.json"))
```

## 8. Leak safety: what is enforced, and what is not

Enforced in code:

- **Tools cannot see past the cut-off.** Search, table lookups and screening all receive the cut-off from
  the session, not from the model. Documents count from their publication time (H.4.1: 4:30 p.m. ET on
  release day).
- **Evidence must predate the cut-off.** Both the spec-set schema and the tools reject later citations.
- **Series are point-in-time.** Each weekly value uses only its own filing, and transforms look only
  backwards. The test suite checks that adding later weeks never changes earlier values.
- **Timing is the same as the other H.4.1 covariates.** `data.py` applies the release-day timing and the
  one-business-day lag.

Not enforceable, so handle it with protocol:

- **The model knows later history.** It knows 2008 and 2020 happened. The instruction tells it to argue
  only from mechanisms and retrieved evidence, but a cut-off cannot erase its training. Treat performance
  on periods the model has read about with suspicion. The cleanest test is a period after the model's
  training data, or signals whose mechanism is generic (any facility, any discount-window surge) rather
  than tied to one episode.
- **Selection.** Running discovery many times and keeping the best-looking set leaks just as surely.
  Fix the cut-off and the number of runs before looking at out-of-sample results.
- **The screen is in-sample.** Its correlations decide nothing.

Recommended protocol: discovery cut-off = end of the training window → build → evaluate only on dates
after the cut-off, with the validation gate (§9). Feeding gate verdicts back to the agent releases
information from the gate window, so a second round must be judged on a **later** window (see §9).
The gate never enters the protected 2026 eval window unless explicitly allowed.

## 9. The validation gate

`signal_agent/validation_gate.py` answers, for each signal in a run record: did it help forecast BAA10Y
on dates the agent could not see? It runs in the repo-root environment and builds any signal that is not
built yet through the BAA10Y interpreter.

**Window.** Weekly origins (stride 5) from the first business day after the discovery cut-off to
2025-12-31 by default. It refuses to reach into 2026, the protected eval (`specs/baa10y_eval_2026.yaml`),
unless explicitly allowed.

**Test 1: CRPS lift.** For each horizon (default 5 and 21 business days) the gate backtests a baseline
with the repo's `backtest()` harness and its CRPS scoring, then the same model plus one signal, on the
same origins. The baseline uses the last h-day change, realized volatility and three market covariates
(VIX, 10-year yield, 2s10s), all cached offline. Lift = (CRPS base − CRPS signal) / CRPS base. Its
interval comes from a paired moving-block bootstrap (blocks of max(4, 2h/stride) origins), because
forward windows overlap and volatility clusters. The report also gives the lift on origins that start in
a stress regime.

**Test 2: volatility-regime lead.** H.4.1 signals track the size of moves more than their direction, so
the gate asks whether a signal anticipates next-month spread volatility **beyond what current volatility
already says**: the rank correlation between the signal (times its expected sign) and next-month realized
volatility after regressing out current volatility, with a block-bootstrap interval. Without that control,
any signal that merely echoes today's volatility would look like a leading indicator. It also reports the
AUC for the onset of a stress regime within a month, from calm origins. The regime label is the
realized-volatility ratio of `driverAnalysis.md` (30-day volatility over its trailing 3-year median;
1.25 or more is elevated or extreme), computed causally.

**The forecaster.** `predictors/location_scale.py`: a ridge regression for the median, a second ridge
regression for log variance, and the empirical distribution of standardized residuals for the tails.
A signal can shift the median, widen or narrow the interval, or both, which suits volatility-type
signals. It refits at every origin in milliseconds. LightGBM, as in the notebook, takes about 12 s per
origin, hours for a full gate run, so it is available only as `--model lightgbm` for a confirmation run
on a coarser grid (`--stride 21`). All models in one gate run train from the same date: the latest start
among the signals.

**Verdicts** (`decide_verdict`; "reliably" means the interval excludes zero):

| Verdict | When |
|---|---|
| keep | CRPS improves reliably at one horizon or more and gets reliably worse at none |
| drop | CRPS gets reliably worse and never reliably better; or no gain anywhere and no volatility lead |
| revise | Mixed horizons; a volatility lead without a CRPS gain; a gain too noisy to trust; or the signal barely moved in the window (it differs from its most common value at under 2% of origins) |

The activity rule matters. A signal that is constant in the window can still change the forecast,
because the model learned a coefficient for it in training, and that shift can look like a reliable gain.
That is not evidence about the signal, so the gate withholds judgment.

**Outputs.** `gate_<cutoff>_<time>.json` and a markdown summary, next to the run record by default.

**Feedback.** `run_signal_discovery(cutoff, gate_report=...)` puts each signal's verdict, reason, lift
and lead into the brief as `previous_round`. The instruction tells the agent to resubmit kept signals
unchanged, change and rename revised ones, and leave dropped ones out. This releases information from the
gate window, so the honest sequence is:

1. Round 1 at cut-off C; gate on window A (for example C to 2019-12-31).
2. Round 2 at the same cut-off C, with the round-1 report.
3. Gate round 2 on a later window B (for example 2020 to 2025). Neither round saw it, so B is the
   confirming test.

**Multiple testing.** Six signals at two horizons is 12 tests at a 90% interval, so about one spurious
"reliable" result is expected by chance. The report records the number of tests. Treat a single kept
signal as a candidate to confirm on a later window, not as a finding.

### First results (hand-written specs, cut-off 2010-12-31)

Window 2011-01-03 to 2025-12-31, 783 weekly origins, about 10 minutes for two signals. Baseline CRPS is
3.60 bp at 5 days and 8.83 bp at 21 days.

| Signal | Verdict | Lift h=5 (90% CI) | Lift h=21 (90% CI) | Vol lead (90% CI) |
|---|---|---|---|---|
| `pdcf_usage` (PDCF lending, log level) | revise | +0.24% (−0.07, +0.55) | +0.11% (−0.63, +0.86) | −0.04 (−0.12, +0.04) |
| `facility_text` (filings mentioning 13(3) or a liquidity facility) | revise | −0.12% (−0.41, +0.15) | −0.55% (−1.20, +0.13) | +0.14 (+0.03, +0.25) |

Neither signal earns a keep. PDCF was dormant until it reopened in March 2020 (active at 7% of origins), so
its small gain rests on one episode. The facility-text count does anticipate next-month volatility beyond
current volatility, but the forecaster does not turn that into lower CRPS, which is the "revise" case.
On the same specs, a short 2011–2012 window showed both signals constant and correctly withheld
judgment, although the facility-text model showed a "reliable" +2% at 21 days there: the activity rule
at work.

## 10. Status and testing

- **Tested without an LLM:** the worker and all five tools on the real stores, including rejection of bad
  names, late evidence and a wrong cut-off. Also the full path from spec set to parquet to `data.py`
  covariate. For example, the PDCF value used on Fri 3 Oct 2008 is the 1 Oct statement released Thu 2 Oct.
- **Unit tests:** `tests/test_signal_builder.py` covers backward-only transforms, evidence and name
  validation, zero-before-existence for facility lines with the `as_of` cut, and per-filing text scoring.
  Run them with the other RAG tests from `tests/`.
- **Gate tests:** `tests/test_validation_gate.py` (repo-root environment) checks that the forecaster's
  interval follows a covariate that drives volatility and keeps its coverage under fat tails; that
  training never uses a change ending after the newest observation; that the regime label is causal;
  that the lead test rewards a signal announcing volatility shifts but not one that echoes current
  volatility; and the verdict rules. Breaking the volatility control or the causality on purpose makes
  the matching test fail.
- **Gate run end to end** on hand-written specs (results in §9).
- **Not yet done: a live agent run.** It needs the Vector proxy credentials. The first run should use a
  cut-off such as 2014-12-31, and its spec set and tool log should be reviewed by hand.

Screening on hand-written specs (cut-off 2010–2012) shows a pattern worth keeping in mind: H.4.1 signals
line up with the **size** of later BAA10Y moves (rank correlation about 0.14–0.34), not their direction.
They are volatility-regime signals. That suits the interval width of a probabilistic forecast better than
its median.

## 11. Extending it

- **More sources:** add a source kind (for example, a ratio of two table lines, or a footnote-amount
  extractor for `FRBNYLoanCPFF`) in `signal_specs.py` and `SignalBuilder.raw_series`; the agent sees it
  through the schema in its brief.
- **Tracing:** `run_signal_discovery(..., enable_langfuse_tracing=True)` tags the run in Langfuse; see the
  roadmap's trace-based auditing entry.
- **Skills:** tool-usage playbooks, as in `starter_agent/skills/`, could hold era notes (label changes,
  facility timelines) so the agent writes better aliases.
