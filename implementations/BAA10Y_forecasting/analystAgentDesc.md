# Analyst agent: study notes

Code: [analyst_agent/agent.py](analyst_agent/agent.py) · task specs: [tasks.py](tasks.py) · skills: [analyst_agent/skills/](analyst_agent/skills/) · notebook: [03_BAA10Y_analysis_agent_tests.ipynb](03_BAA10Y_analysis_agent_tests.ipynb)

## 1. What it is

The analyst agent is still **one ADK `LlmAgent`**, but `agent.py` provides **five configurations** of it, from bare to fully equipped. It does two kinds of work:

- **Forecasting:** produce a calibrated 13-quantile forecast (like the starter, with a richer payload).
- **Analysis:** explain a supplied model forecast, diagnose volatility, interpret credit drivers, and write scenarios. This is the "one agent, three tasks" pattern in `tasks.py`.

## 2. The five configurations

| Factory | Tools | Skills | Typical use |
|---|---|---|---|
| `build_baa10y_basic_config` | none (plus `set_model_response` in forecast mode) | none | baseline LLM forecaster: payload only |
| `build_baa10y_news_config` | `search_web` (with verifier) | none | forecaster grounded in news |
| `build_baa10y_code_exec_config` | `search_web`, `run_code` (E2B), skill loader | `statistical-analysis`, `credit-driver-analysis` | forecaster that computes diagnostics in code before answering |
| `build_baa10y_tool_config` | `search_web`, `run_forecast` (AutoARIMA `ForecastTool`) | none | forecaster with a fixed, auditable statistical anchor |
| `build_baa10y_multitask_news_config` (**this is `root_agent` for `adk web`**) | `search_web`, `run_code`, skill loader, `load_baa10y_analysis_payload` | both skills | interactive analysis and the trajectory / shock / scenario tasks |

Note: `run_code` and the two skills were added to the multitask config on 2026-08-22 (commit `3f0facd`). Before that, it had only `search_web` + `load_baa10y_analysis_payload`. That matters for the notebook-03 results; see `driverAnalysis.md`.

Defaults: analyst model = `LITE_MODEL`, search model = `LITE_MODEL`, verifier model = `ADVANCED_MODEL` (3 attempts, confidence threshold 8).

## 3. Tools

| Tool | Purpose |
|---|---|
| `search_web` | Cutoff-fenced news search with a verifier model; must be called with `cutoff_date = as_of` |
| `run_code` | E2B Python sandbox; all data comes from the JSON payload |
| skill loader (`list_skills`, `load_skill`, `load_skill_resource`) | Opens a skill and its `references/` files |
| `load_baa10y_analysis_payload(question, as_of, horizon_business_days)` | **For `adk web` use.** Builds the same leak-safe payload the pipeline would, so a user can type a plain question without pasting JSON. An empty `as_of` means the latest available date; the horizon defaults to 21 days and must be 1, 5 or 21. |
| `run_forecast` | AutoARIMA baseline on data up to the cutoff (only in the tool config) |
| `set_model_response` | Submits the structured JSON |

## 4. Skills (both are "code-pattern" skills; neither has scripts)

### `statistical-analysis` (meant to run first)
`SKILL.md` + `references/analysis-patterns.md` (+ `baa10y_benchmarks.json` with historical move statistics per horizon).

It works on the **daily part of the target history** (about the last 6 months; see §5):

| Pattern | Computation | Output |
|---|---|---|
| 1 Volatility regime | `rolling(30).std()` of the target. ratio = latest rolling std ÷ median rolling std. **<0.75 low, <1.25 normal, <1.75 elevated, else extreme** | regime, current vol, median vol |
| 2 Anomaly | `z = latest value ÷ latest 30-obs rolling std`; anomalous if \|z\| > 2.5 | z-score |
| 3 Analysis window | elevated/extreme or \|z\|>2.5 → **15** obs; low and not anomalous → **45**; otherwise **30**. Then the median and std of that window. | window, statistical center, uncertainty |

### `credit-driver-analysis` (meant to run second)
`SKILL.md` + `references/driver-patterns.md`.

| Pattern | Computation |
|---|---|
| 1 Driver movements | For each covariate over the selected window: level series → net = last − first; log-return or 1-day-change series → net = sum. `move_z = net ÷ (std of daily moves × √n)`. Slow macro series (CPI, unemployment, Fed funds…) are **context only**: compare the latest release with the previous *distinct* value. VIX level becomes context when the VIX return exists. |
| 2 Evidence translation | Fixed direction and weight per driver: HYOAS observed (+1, w3), HYOAS proxy (+1, w2), VIX return (+1, w2), NASDAQ return (−1, w2), dollar (+1, w1), oil (−1, w1). `credit_score = direction × move_z`; above +0.75 = widening, below −0.75 = tightening, otherwise neutral. **Positive = widening.** Treasury yields, 2s10s, gold, Fed funds, CPI and unemployment are never scored. |
| 3 Combined conclusion | Weighted average of scores clipped to ±3. Above +0.5 = widening, below −0.5 = tightening, otherwise mixed. Report the strongest supporting and contradicting drivers. Must **not** override the model's forecast. |

## 5. What the agent sees (payload)

`BAA10YForecastPromptBuilder` (forecast mode) or `BAA10YMultitaskPromptBuilder` (analysis tasks / `adk web`):

- `target_history_csv` from `compress_history()`: **daily values for the last 6 months, weekly averages before that**. This keeps the prompt short, but older periods (such as 2008 or 2020) are only visible as weekly means.
- `covariate_history`: the **last 21 rows** of each covariate (default panel plus the HYOAS series).
- Forecast mode also gets `target_summary` (recent mean, std, min, max over 252 days) and `standard_quantiles`. Analysis mode gets `task_spec` and `origin_target_change_bps`.

## 6. The analysis tasks (`tasks.py`)

| Task | Output schema |
|---|---|
| `trajectory` | `ContinuousAgentForecastOutput`: 13 quantiles at the horizon |
| `shock` | `DiscreteAgentForecastOutput`: probability that the 21-day change exceeds **+20 bp** |
| `scenario` | `ScenarioAgentForecastOutput`: scenario cards (probability, range, key drivers) |

Same agent and persona; only the task spec and output schema change.

## 7. Prompt rules worth knowing

- Separate **observed evidence → economic interpretation → conditional scenarios**, and state the observation window behind each claim.
- No causal claims ("consistent with", not "caused by").
- Observed HYOAS and the HYG-DGS3 proxy are one factor, never two confirmations.
- When search verification fails: say there is no verified news; don't fill the gap from memory.
- When explaining a supplied model forecast, copy the predictor id and point forecast exactly; don't alter them.
- Free-form `adk web` answers use the headings Observed Evidence / Economic Interpretation / Conditional Scenarios / Limitations.

## 8. Notebook 03 (integration tests)

1. Test 1: tool registration (expects `search_web` and `load_baa10y_analysis_payload`).
2. Test 2: the interactive loader produces the same payload as `tasks.py`.
3. Test 3: eight natural-language prompts (6 dated 2026-07-30, plus COVID and GFC). Analysed in `driverAnalysis.md`.
