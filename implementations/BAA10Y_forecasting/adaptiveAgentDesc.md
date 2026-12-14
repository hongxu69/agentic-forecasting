# Adaptive agent: study notes

Code: [adaptive_agent/](adaptive_agent/) (`agent.py`, `skill_tools.py`, `optimizer.py`, `tuner.py`, `skill_state.py`) · state: [adaptive_agent/state/](adaptive_agent/state/) · notebooks: [04_BAA10Y_adaptive_agent_tests.ipynb](04_BAA10Y_adaptive_agent_tests.ipynb), [04_BAA10Y_adaptive_agent_tests_withHYOAS.ipynb](04_BAA10Y_adaptive_agent_tests_withHYOAS.ipynb)

## 1. What it is

The adaptive agent is a **model-tuning coordinator**, not a forecaster. It is one ADK `LlmAgent` on `ADVANCED_MODEL` (`gemini-3.5-flash`) that:

- runs bounded hyper-parameter searches for **LightGBM** (Optuna TPE) or the **LLM-Process** predictor `llmp_sampled_trajectory` (Optuna grid);
- reads the CRPS diagnostics after each round and picks the **search focus** for the next round;
- freezes a finalist and requests **one** independent validation;
- records every trial and decision in a YAML state file.

The agent never writes code, never edits model weights, and **never invents parameter values**: Optuna proposes the numbers. "Adaptive" means it adapts its *next tool decision* to stored evidence.

**Correction to my earlier answer:** this agent has **no `SKILL.md` skills** (`skills_dirs=[]`), and no search or code execution either. The "skill" files (`skill_tools.py`, `skill_state.py`) are named that way, but the thing that persists and evolves is the **tuning state YAML** (trials, studies, frozen and promoted configs). The agent does not rewrite a playbook.

## 2. Tools (built in `skill_tools.py::build_baa10y_tuning_tools`, run in the host process)

| Tool | What it does |
|---|---|
| `get_tuning_state` | Read the saved ledger. This is the source of truth, not the conversation. |
| `list_tuning_candidates` | List fixed, named candidates (legacy) |
| `get_search_space` | Show parameter ranges, focus actions and the trial cap for a method |
| `run_adaptive_search(method, horizon, covariate_panel, max_trials, focus_action)` | Start or resume an Optuna study. `max_trials` is **cumulative** for the study. |
| `get_search_diagnostics` | Deterministic comparison of each trial with the matching benchmark (see §5) |
| `freeze_search_candidate(study, candidate_id, reason)` | Lock the finalist; refused unless `robust_candidate` is true |
| `run_frozen_validation` | Benchmark vs. finalist on `validate_2025` (LLMP: 3 repetitions each); recommend `promote_tuned` or `retain_baseline` |
| `compare_tuning_trials` | Compare trials within one study |
| `promote_tuning_candidate` / `reject_tuning_candidate` | Record the final decision. Promotion needs at least 0.1% CRPS improvement on at least 12 validation predictions, and only when the user asks. |
| `run_tuning_trial` | Legacy: run one named fixed candidate |

## 3. Studies and windows

A **study** is one combination of method × horizon (1/5/21) × covariate panel (`target_only`, `default`, `default_plus_hyoas`). These identifiers are immutable: the agent must stop rather than switch if something fails.

| Window (YAML spec) | Role |
|---|---|
| `tune_development_2025` (Jan–Apr) | diagnostic CRPS |
| `tune_inner_validation_2025` (May–Aug) | **Optuna objective** (inner-validation mean CRPS) |
| `tune_paired_2025` | logical name for the two above, stored together; not a YAML file |
| `validate_2025` (Sep–Dec) | independent check, run **once**, after freezing |
| `eval_2026` | protected; never used for any tuning decision (at most 5 runs, logged in `state/eval_2026_runs.yaml`) |

Every trial is a pair of walk-forward backtests (refit at every origin), scored by CRPS.

## 4. Search spaces and the LLM's lever

**LightGBM (TPE, `n_startup_trials=5`, seed 42, cap 18 trials):**
- `lags` ∈ {3, 5, 10, 21}; `lags_past_covariates` ∈ {3, 5, 10, 21} (when the panel has covariates)
- `tree_shape` ∈ {depth3/7 leaves, depth4/15, depth6/31, unlimited/15, unlimited/31}
- `n_estimators` 50–400 (step 50), `learning_rate` 0.02–0.15 (log scale), `min_child_samples` ∈ {10, 20, 40}
- `reg_alpha` 0–2, `reg_lambda` 0–5, `subsample` ∈ {0.7, 0.85, 1.0}, `colsample_bytree` ∈ {0.7, 0.85, 1.0}

**LLMP (grid, cap 12):** `n_samples` ∈ {8, 12, 16} × `history_window` ∈ {32, 48, 64, 96}. Never run on `stress_2020`.

**Focus actions are the LLM's only lever.** They queue a few *partial* parameter templates (`study.enqueue_trial`) that Optuna fills in and tries first. After that, TPE continues as normal.

| LightGBM action | Queued templates |
|---|---|
| `broad_search` (first round only), `continue_tpe` | none: plain TPE |
| `reduce_complexity` | tree shape depth3/7, depth4/15 |
| `regularize_more` | (α 0.5, λ 2), (α 1, λ 4) |
| `stabilize_boosting` | (lr 0.03, 300 trees), (lr 0.05, 200 trees) |

LLMP actions (`increase_samples`, `shorter_history`, `longer_history`, `continue_grid`) only reorder the remaining grid points.

## 5. Governance gates (deterministic, in `optimizer.get_search_diagnostics`)

For each trial, compared with the matching benchmark:

- `development_improvement_pct` and `inner_validation_improvement_pct` (CRPS improvement %);
- `generalization_gap_pct` = 100 × (inner-val CRPS − dev CRPS) ÷ dev CRPS (how much worse the trial does on unseen months);
- **`possible_overfitting`** = improves on development but not on inner validation, **or** gap worse than the benchmark's by more than 10 points;
- **`robust_candidate`** = improves on both windows **and** not possibly overfit.

Freezing requires `robust_candidate`. If nothing is robust, keep the benchmark.

## 6. The standard workflow (from the system prompt)

1. `get_tuning_state` → `get_search_space`
2. `run_adaptive_search(max_trials=6, focus_action="broad_search")`
3. `get_search_diagnostics` → review → choose one focus action
4. Resume the same study to 12 trials in total → `get_search_diagnostics`
5. `freeze_search_candidate` (or stop and keep the benchmark)
6. `run_frozen_validation` on `validate_2025` → recommendation
7. Promotion only on explicit user request

Report format each round: method, horizon, panel, trial count, benchmark vs. best CRPS on both windows, gap, flags, chosen action and evidence, next step. Phrase overfitting as "consistent with possible overfitting", never as proof.

## 7. State on disk

`adaptive_agent/state/<track>/tuning_state.yaml` (for example `lightgbm_h5_default`, `lightgbm_h1_default_plus_hyoas_no_gold_v2`) stores trials (parameters, both CRPS values, gap), studies, the frozen candidate and decisions. Optuna's own history is in `state/optuna.db`. The agent re-reads state at each step, so a run can stop and resume later.

## 8. How it differs from plain Optuna tuning (slide 11)

| | Adaptive agent | Notebook Optuna tuning (`lgbm_quantile_tuning.py`) |
|---|---|---|
| Who steers | LLM picks focus actions between rounds; human authorizes each run | nobody; plain TPE |
| Parameters | one shared config for all quantiles | per-quantile (base + slope × tail distance, 14 dims → 13 configs) |
| Gates | overfitting and robustness flags, freeze before validation, promotion threshold | validation must end before the test cutoff |
| Memory | YAML ledger + Optuna DB | SQLite study per scenario |
