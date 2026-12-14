# Box 15: Signal validation gate

**In the diagram:** "does it lead volatility-regime shifts?", "CRPS lift vs. baseline on held-out data",
"keep, drop, or send back to the agent".
**Fed by:** box 14 (Feature store).
**Feeds:**

- box 16, "kept signals";
- box 11 (through box 10), "feedback: keep / drop / revise".

## What it does

It judges each discovered signal on what happened **after** the discovery cut-off. The test window
runs over weekly origins from the first business day after the cut-off to 2025-12-31 by default. It
never enters the protected 2026 evaluation unless that is explicitly allowed.

It runs two tests:

1. **CRPS lift.** For each horizon (5 and 21 days), it backtests a baseline forecaster with market
   covariates only (VIX, 10y yield, 2s10s) against the same forecaster plus the signal.
   - Lift = (CRPS_base − CRPS_signal) / CRPS_base.
   - The interval is a 90% paired moving-block bootstrap, because forward windows overlap and volatility clusters.
   - The lift on origins that start in a stress regime is also reported.
2. **Volatility-regime lead.** It asks whether the signal anticipates next-month spread volatility
   **beyond current volatility**.
   - The statistic is the rank correlation of (signal × expected sign) with next-21-day realized volatility, after current volatility is regressed out. It has a bootstrap interval.
   - It also reports the AUC for the onset of a stress regime from calm origins.
   - The regime label is the 30-day volatility divided by its trailing 3-year median; a ratio of 1.25 or more is stress. It is computed causally.

The verdict rules are in [`decide_verdict`](../../signal_agent/validation_gate.py#L210):

| Verdict | When |
|---|---|
| **keep** | Reliably helps at some horizon and reliably hurts at none |
| **drop** | Reliably hurts and never helps, or has no positive lift and no lead |
| **revise** | Everything else: mixed horizons, lead without a CRPS gain, a noisy gain, or a signal that was inactive in the window |

## Code

| File | Status | Role |
|---|---|---|
| [`signal_agent/validation_gate.py`](../../signal_agent/validation_gate.py) | new | The gate. See the lists below |
| [`predictors/location_scale.py`](../../predictors/location_scale.py) | new | [`LocationScalePredictor`](../../predictors/location_scale.py#L108), the fast forecaster the gate refits at every origin |
| [`predictors/__init__.py`](../../predictors/__init__.py) | changed | Exports `LocationScalePredictor` |
| [`tests/test_validation_gate.py`](../../tests/test_validation_gate.py) | new | Gate and model tests |

What `validation_gate.py` provides:

- Configuration: [`GateConfig`](../../signal_agent/validation_gate.py#L71) sets the window, horizons, stride, model, baseline covariates, interval level and number of bootstrap draws.
- Statistics:
  - [`volatility_regime`](../../signal_agent/validation_gate.py#L91);
  - [`block_bootstrap_ci`](../../signal_agent/validation_gate.py#L104);
  - [`crps_lift`](../../signal_agent/validation_gate.py#L123);
  - [`regime_lead`](../../signal_agent/validation_gate.py#L148);
  - [`activity`](../../signal_agent/validation_gate.py#L197): a signal is inactive if it moves away from its usual value at fewer than 2% of origins.
- Running:
  - [`ensure_signals_built`](../../signal_agent/validation_gate.py#L256) runs box 12's builder in the BAA10Y environment when a signal is missing or stale;
  - [`run_gate(specs_path, cfg, out_dir)`](../../signal_agent/validation_gate.py#L315) runs the repo's `backtest()` harness for the baseline and for each signal.
- Output:
  - [`render_markdown`](../../signal_agent/validation_gate.py#L440);
  - [`feedback_for_agent`](../../signal_agent/validation_gate.py#L470) and [`load_feedback`](../../signal_agent/validation_gate.py#L489) give the compact verdicts that go back to box 10.

How the forecaster works:

- The spread change is modeled as y = μ(x) + σ(x)·z.
- μ is a ridge regression. log σ² is a ridge regression on the log squared residuals, followed by a weighted refit of μ.
- z follows the empirical standardized residuals, so the fat tails come from the data.
- The features are the last h-day change, log 21-day volatility and the covariates.
- It takes about 0.14 s per origin. LightGBM takes about 12 s, so it is offered only as `--model lightgbm` for a coarser confirmation run.

## Inputs and outputs

- **Reads:**
  - a spec set, or a discovery-run record from box 11;
  - the signal series and covariates through `data.py` (box 14).
- **Writes:** `gate_<cutoff>_<timestamp>.json` and `.md`, next to the spec file unless `--out-dir` is given. Pass the `.json` to `run_signal_discovery(..., gate_report=...)` for the next round.

## Run it

Run in the repo-root environment, from `implementations/BAA10Y_forecasting/`:

```
../../.venv/Scripts/python.exe -m signal_agent.validation_gate --specs <run record or spec set JSON> \
    [--window-start YYYY-MM-DD] [--window-end YYYY-MM-DD] [--horizons 5 21] [--stride 5] [--model location_scale|lightgbm]
```

## Tests

`PYTHONPATH=. ../../.venv/Scripts/python.exe -m pytest tests/test_validation_gate.py` runs:

- scale recovery and 90% coverage under fat tails;
- a check that the design never trains on changes ending after the newest observation;
- a check that the regime label is causal;
- a check that the lead test rewards anticipation but not an echo of current volatility;
- seven verdict cases.

## First results

The two hand-written test specs were run with a cut-off of 2010-12-31, on 783 weekly origins in 2011–2025. Both came out **revise**:

| Signal | Lift at 5 days | Lift at 21 days | Volatility lead |
|---|---|---|---|
| `pdcf_usage` | +0.24%, not reliable | +0.11%, not reliable | None; active at only 7% of origins (2020) |
| `facility_text` | About 0 | About 0 | +0.14, interval (0.03, 0.25) |

## More detail

- [`../../signalDiscoveryAgentDesc.md`](../../signalDiscoveryAgentDesc.md) §9 covers the gate design, results and caveats: multiple testing, and why feedback needs a later window.
