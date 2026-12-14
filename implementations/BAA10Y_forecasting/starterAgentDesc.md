# Starter agent: study notes

Code: [starter_agent/agent.py](starter_agent/agent.py) · skills: [starter_agent/skills/](starter_agent/skills/) · notebook: [99_starter_agent.ipynb](99_starter_agent.ipynb)

## 1. What it is

The starter agent is the smallest BAA10Y agent. It is meant as a template to read and modify. It is **one Google ADK `LlmAgent`** with:

- a short persona (a corporate-credit analyst who is conservative about direction);
- up to three tools: news search, a code sandbox, and a skill loader;
- up to three skills (Markdown playbooks).

It runs in two modes:

| Mode | How you call it | What you get |
|---|---|---|
| **Talk** (open-ended) | `adk web`, or `AdkTextRunner` in notebook 99 §2 | Free-text answers. No schema and no score. |
| **Forecast** | Wrapped as a `Predictor` (`build_starter_agent_predictor`) and run on a `ForecastContext` | A JSON forecast with 13 quantiles that can be backtested and scored with CRPS |

The default model is `LITE_MODEL` (`gemini-3.1-flash-lite-preview`) through the Vector proxy.

## 2. Tools vs. skills

- **Tool = something the agent can *do*.** A Python function it calls that runs code and returns a result.
- **Skill = something the agent can *read*.** A `SKILL.md` playbook that explains how to do a task well. The starter skills contain no executable code.

### Tools (attached in `aieng/forecasting/methods/agentic/agent_factory.py::build_adk_agent`)

| Tool | What it does | When attached |
|---|---|---|
| `search_web` | Google search through the proxy, fenced at `cutoff_date`. A second "verifier" model checks each result is from before the cutoff and returns `[SEARCH_VERIFICATION_FAILED]` if it can't confirm it. | `enable_search=True` (the default) |
| `run_code` | Runs Python in an E2B sandbox | `enable_code_exec=True` (off by default; needs `E2B_API_KEY`) |
| `SkillToolset` (skill loader) | Lets the agent list skills and open a skill's full text and reference files | whenever at least one skill is attached |
| `set_model_response` | Submits the final JSON. A flat-schema shim, because the proxy rejects nested Pydantic schemas. | only in forecast mode (an output schema is set) |

### Skills (in `starter_agent/skills/`)

| Skill | Teaches | Paired tool | Attached when |
|---|---|---|---|
| `forecasting` | The output contract: JSON shape, the 13 standard quantiles (0.025–0.975), monotone quantiles, point forecast = median, calibration advice, HYOAS rules (prefer the observed series, don't double-count it with the proxy) | `set_model_response` | always |
| `research-playbook` | Always pass `cutoff_date = as_of`; one topic per query; ask for present facts, not predictions; how to weigh sources; what to do when verification fails | `search_web` | with search |
| `code-analysis-playbook` | Parse the JSON payload (there are no disk files), compute a few diagnostics before forecasting, the sandbox keeps state within a turn | `run_code` | with code execution |

### How they connect

1. **Each tool brings its own skill.** `build_starter_agent_config` adds a tool's skill only when the tool is switched on, so the persona prompt never needs editing.
2. **Skills load on demand.** ADK puts only each skill's *name and description* into the system prompt. The agent reads the full `SKILL.md` when it decides it needs to, through the skill-loader tool. That's why the descriptions read like triggers ("Load this before your first search_web call", "Load this ONLY when your task payload asks for a forecast").
3. **The persona says nothing about schemas or tools.** `_build_starter_instruction()` is only identity and behaviour. The JSON schema arrives in the *user payload* (`_StarterForecastPromptBuilder`) only when a forecast is requested, so the agent stays conversational otherwise.

## 3. What the agent sees in forecast mode

The payload is built by `BAA10YStarterPromptBuilder`, then wrapped by `_StarterForecastPromptBuilder`. It contains:

- `task`, `as_of`, `horizons`, `standard_quantiles`;
- `target_summary`: last value, last date, number of observations;
- `target_history_csv`: the last 64 values of the target (`history=64`);
- `covariate_snapshot`, optional: the **latest single value** of each requested covariate (for example the HYOAS series). It's leak-safe because the context only holds data released by `as_of`;
- `instructions` + `output_schema`: "call `set_model_response` with JSON matching this schema".

The target is `baa10y_change_{N}b = 100 × (S[t] − S[t−N])` in basis points, the change in the spread over N business days, not the spread level.

## 4. One forecast, step by step (search on, code off)

1. The harness builds a cutoff-safe `ForecastContext` at origin `as_of` and creates the payload.
2. The agent sees the `forecasting` skill's description and loads it, getting the JSON contract.
3. It loads `research-playbook`, then calls `search_web(query, cutoff_date=as_of)` a few times. Search runs inside a sub-call; the verifier filters out anything from after the cutoff.
4. It reasons over the target history, the covariate snapshot and the verified news.
5. It calls `set_model_response` with 13 quantiles, a point forecast and a rationale.
6. `AgentPredictor` parses the result into a `ContinuousForecast`, which the backtest scores with CRPS.

## 5. Notebook 99 walkthrough

- §1 Build the config (`enable_search`, `enable_code_exec`).
- §2 **Talk**: ask a free question.
- §3 **Score one prediction**: pick the most recent origin whose 5-day outcome is already known, forecast it, and check whether the actual value fell inside the **80% band** (q0.10–q0.90). This is a single-origin demo, not a backtest metric.
- §4 Repeat **without HYOAS** covariates to compare.
- "Make it yours": flip code execution on, add covariates, edit the skills.

## 6. How to extend it

| You want to… | Edit |
|---|---|
| Change strategy, domain focus or rules | a `SKILL.md` (no code) |
| Change the persona | `_build_starter_instruction()` |
| Give the agent more data in the prompt | `BAA10YStarterPromptBuilder` (for example covariate *histories* rather than a single snapshot) |
| Give it a new ability (for example query the H.4.1 RAG index or fetch a FRED series) | add a Python tool via `AgentConfig.function_tools`, plus a matching skill explaining how to use it |
| Use a stronger model | `build_starter_agent_config(model=ADVANCED_MODEL)` |

## 7. Things to remember

- `root_agent` is created lazily (module `__getattr__`) so that `adk web` can load it.
- Everything goes through the Vector proxy (`OPENAI_BASE_URL`, `OPENAI_API_KEY`); code execution also needs `E2B_API_KEY`.
- The LLM forecasts from history it has seen, so LLM agents are **not** evaluated on 2020 (the stress window is numerical-only).
