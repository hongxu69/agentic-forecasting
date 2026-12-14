# Box 16: Forecasting and evaluation

**In the diagram:** "spread history + market covariates", "+ selected H.4.1 signals; compare with baseline".
**Fed by:**

- box 14 (Feature store);
- box 15, "kept signals".

## What it does

It is where H.4.1 signals are used: the BAA10Y forecasting experiment. Probabilistic forecasts of the
1-, 5- and 21-day spread change are backtested with and without the selected covariates, scored by
CRPS and direction metrics, and compared on a leaderboard.

A signal that the gate kept is used here by adding its id, `signal_<name>_l1b`, to the predictor's
`covariate_series_ids`. Nothing else changes.

## Code

| File | Status | Role |
|---|---|---|
| [`data.py`](../../data.py) | changed | `build_baa10y_multivariate_service(covariate_series_ids=...)`: the target, the market covariates and the H.4.1 covariates, including discovered signals (box 14) |
| [`predictors/`](../../predictors/) | changed | Recipes: `build_baa10y_llmp_sampled_trajectory` (LLM process) and the new `LocationScalePredictor` (box 15). The numerical methods (naive, ETS, AutoARIMA, Darts LightGBM) come from `aieng.forecasting.methods` directly |
| [`leaderboard.py`](../../leaderboard.py) | existing | `build_leaderboard`: CRPS and direction metrics per predictor |
| [`01_BAA10Y_multivariate_backtest.ipynb`](../../01_BAA10Y_multivariate_backtest.ipynb) | existing | The multivariate backtest notebook |
| [`analyst_agent/`](../../analyst_agent/), [`adaptive_agent/`](../../adaptive_agent/), [`starter_agent/`](../../starter_agent/) | existing | Agentic forecasters that can take the same covariates |

## Inputs and outputs

- **Reads:** the `DataService` from box 14.
- **Writes:** predictions and leaderboards, through the repo's backtest harness and cache.

## Evaluation rule

2026 is the protected evaluation window. Signal discovery (box 11) and the gate (box 15) stay before
it, so a signal's final score on 2026 is a clean out-of-sample test.

## More detail

- [`../../README.md`](../../README.md): the use case.
- [`../../analystAgentDesc.md`](../../analystAgentDesc.md), [`../../adaptiveAgentDesc.md`](../../adaptiveAgentDesc.md), [`../../starterAgentDesc.md`](../../starterAgentDesc.md): the agentic forecasters.
