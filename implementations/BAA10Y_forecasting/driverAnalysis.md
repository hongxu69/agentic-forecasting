# "Analyst agent delivers structured research outputs": where it ran and what was done

This note traces the 8-row results table in the post (8/8 cases completed, 2 skill families, COVID + GFC coverage) back to the code and the saved notebook outputs, and checks the reported numbers.

## 1. Where the analysis took place

| Item | Location |
|---|---|
| Notebook | [03_BAA10Y_analysis_agent_tests.ipynb](03_BAA10Y_analysis_agent_tests.ipynb), **"Test 3: task-style prompt suite"** (cells 9–11) |
| The 6 dated cases | `SKILL_TEST_CASES` (cell 9), all "as of 2026-07-30" and about the **21-business-day** target `baa10y_change_21b` |
| COVID and GFC cases | `SKILL_REAL_WORLD_CASES` (cell 10), added in commit `79e1fb4` (2026-08-16) |
| Runner | cell 11: `AdkTextRunner`, a fresh ADK session per prompt, Langfuse tracing **off** |
| Agent | `build_baa10y_multitask_news_config()` in [analyst_agent/agent.py](analyst_agent/agent.py) (analyst `LITE_MODEL`, search verifier `ADVANCED_MODEL`) |
| Machine | the Vector Coder workspace (`/home/coder/agentic-forecasting`); notebook outputs last saved in commit `dc6923d` (2026-08-20) |

How each prompt ran: the prompt is plain English with no JSON, so the agent first calls **`load_baa10y_analysis_payload`**. That tool builds the same leak-safe payload as `tasks.py`:
- the 21-day target history: **daily for the last 6 months, weekly averages before that**;
- the **last 21 rows** of each covariate.

The COVID and GFC prompts give no date, so the payload is anchored at the latest available date. 2008 and 2020 are therefore visible only as **weekly averages**.

### What "Completed" means
Cell 11 sets `status="completed"` whenever `run_text_async` **did not raise an exception**. It does not check the content, the numbers, or whether a skill was used. The "Skill family" column is the **label the test author attached to each prompt** (`test_case["skill"]`), not a record of what the agent loaded.

### Important: no skills or code were attached when these results were produced
Test 1 of the same saved notebook prints the tools registered on the built agent:

```
Built ADK agent.tools  [search_web, load_baa10y_analysis_payload]
```

Git history agrees. At `79e1fb4` and `dc6923d`, `build_baa10y_multitask_news_config` had **no `code_execution` and no `skills_dirs`**. `run_code` and the two skills (`statistical-analysis`, `credit-driver-analysis`) were added later, in `3f0facd` (2026-08-22), and the notebook hasn't been re-run since.

So in the run behind the post, the agent:
- could **not** load either skill or its reference code patterns;
- could **not** execute Python;
- produced every number by **reading the payload and doing the arithmetic in the model itself**.

That explains most of the inconsistencies below.

## 2. What each case asked, what the skill *specifies*, and what the agent returned

To check the numbers, I recomputed the skill's method on the local FRED cache (`data/fred/BAA10Y.parquet`), truncated at 2026-07-30. The latest 21-day change (+10.00 bp) matches the agent's payload, so the data agree.

| # | Case (post label) | Asked for | Skill method (the intended approach) | Agent answer | Recomputed with skill method | Verdict |
|---|---|---|---|---|---|---|
| 1 | Volatility regime | regime; current 30-obs vol; median rolling vol; ratio | daily part only; `rolling(30).std()`; ratio → low/normal/elevated/extreme at 0.75/1.25/1.75 | **normal**; 13.92 / 14.85 bp; ratio 0.94 | **normal**; 5.03 / 5.22 bp; ratio 0.97 | Label right; vol levels about 2.8× too high (the basis it used is unclear) |
| 2 | Anomaly detection | latest value, rolling std, z, \|z\|>2.5? | z = latest ÷ latest 30-obs rolling std | 10.00 bp; std 28.53 "over available history"; z 0.34; not anomalous | z = 10.00 ÷ 5.03 = **1.99**; not anomalous | Conclusion matches; the method doesn't (it used a long-history std instead of the recent 30-obs one) |
| 3 | Analysis-window selection | 15/30/45 window, median, std, reason | rule: normal and \|z\|≤2.5 → 30 | **30**; median 3.00; std 6.84; reason given in words ("balance") | **30**; median 3.00; std 5.03 | Window and median right; std off; the reasoning didn't use the rule |
| 4 | Driver-movement summary | per driver: treatment, latest, net move, move-z, scorable or context | `driver-patterns.md` Pattern 1 over the selected window | table of 8 drivers, "30-observation window" | — | **Not possible as stated:** the payload holds only 21 covariate rows. Treatments differ from the skill: VIX *level* marked scorable, NASDAQ marked context, but the skill scores NASDAQ and VIX *returns*. Gold and dollar left out. |
| 5 | Widening / tightening evidence | classify each driver; credit score; no double counting | Pattern 2: fixed direction × move-z, weights 3/2/2/2/1/1, **positive = widening** | used a 21-day window; scores −1.5 / −1.0 / +0.5…, **negative = widening**; scored UST10Y, CPI and unemployment | — | Scores are self-described as "illustrative" (not computed). Sign convention is reversed from the skill. It scored series the skill says are context only. It did avoid double-counting HYOAS/proxy and VIX level/return. |
| 6 | Combined driver conclusion | regime, anomaly, window → combined score, signal, confidence, strongest evidence | Pattern 3: weighted average of scores clipped to ±3; ±0.5 thresholds | "heightened volatility regime"; "5-to-10 day window"; score **−0.3** on an invented −1 (tightening)…+1 (widening) scale, yet called "neutral-to-**widening** bias"; moderate confidence | — | **Contradicts case 1** ("normal") and the allowed windows (15/30/45). The score's sign contradicts its own label. |
| 7 | COVID volatility regime | regime over "the COVID period", vols, ratio | (skill only covers the recent daily window) | Feb–Dec 2020; 30-obs vol **68.32**; median **14.24**; ratio 4.80 → **extreme**; peak 195.40 bp in the week ending 2020-03-29 | On the **weekly averages** in the payload: peak weekly mean **195.40 bp, week ending 2020-03-29** (exact match); max 30-obs rolling std 67.55 | Calculated on **weekly** averages, so "30 observations" ≈ 30 *weeks*, not 30 days. "Extreme" is right in substance. |
| 8 | GFC volatility regime | same for GFC | — | Sep 2008–Jun 2009; 63.85 vs median **16.92**; ratio 3.77 → **extreme** | weekly-average 30-obs rolling std peaks at 65.16 in that window | Same weekly basis. The "historical median" differs from case 7 (16.92 vs 14.24) although it's the same series and payload. |

## 3. What kind of analysis this really was

1. **Statistical diagnostics (cases 1–3, 7, 8).** Rolling-volatility regime classification, a z-score outlier check, and a rule-based lookback window. These are descriptive statistics on the **21-day cumulative spread change**. They are useful for sizing forecast intervals (wider in elevated or extreme regimes), not for predicting direction.
2. **Credit-driver interpretation (cases 4–6).** Look at recent moves in VIX, HYOAS (observed and HYG-DGS3 proxy), NASDAQ, the dollar, oil, Treasury yields, 2s10s, Fed funds, CPI and unemployment. Standardize each move, map it to "widening / tightening / context" with fixed economic directions, and combine into a conservative overall signal. It is **associative evidence** (the prompts forbid causal claims) and is meant to support or challenge a model forecast, not replace it.
3. **Stress-period description (cases 7–8).** A volatility-regime label for 2008–09 and 2020, computed on weekly averages. This shows the agent can handle crisis questions in words. It is **not** a forecast evaluation of those crises: those come from the numerical-only `stress_2020` backtest and the 2008 → COVID tuning experiment.

## 3b. Statistical methods, case by case

GFC = **Global Financial Crisis** (2007–09; the acute phase followed the Lehman bankruptcy in September 2008). The GFC prompt used **Sep 2008 – Jun 2009**, and the COVID prompt used **Feb – Dec 2020**.

Every case works on the series **x_t = `baa10y_change_21b`**, the 21-business-day change in the spread in bp. "Method" below means what the skill specifies. In the run behind the post, the model did the arithmetic in its head (no code), so its numbers follow the method only loosely (see §2).

| # | Analysis | Statistical method | Formula / rule | Type |
|---|---|---|---|---|
| 1 | Volatility regime | **Rolling standard deviation** (realized volatility) + **relative-volatility ratio** + threshold classification | σ_t = std(x over the last 30 obs); ratio = σ_latest ÷ median(σ over the daily window); <0.75 low, <1.25 normal, <1.75 elevated, else extreme | Descriptive dispersion statistic; rule-based regime label |
| 2 | Anomaly detection | **Standardized score (z-score)** with a fixed cut-off | z = x_latest ÷ σ_latest (30 obs); anomalous if \|z\| > 2.5. Not de-meaned: it assumes a mean change of about 0. | Outlier screen, not a hypothesis test |
| 3 | Analysis-window selection | **Decision rule**, then **median** (robust centre) and **standard deviation** of the chosen window | elevated/extreme or \|z\|>2.5 → 15 obs; low and not anomalous → 45; otherwise 30 | Rule-based lookback choice + descriptive statistics |
| 4 | Driver-movement summary | **Net move** over the window, scaled by **√n (random-walk scaling)** to a move z-score | level series: net = last − first; return / 1-day-change series: net = Σ moves; move_z = net ÷ (std of daily moves × √n). Macro series: latest release vs. the previous distinct value. | Standardized change; under independent daily moves, an n-day sum has std σ√n |
| 5 | Widening / tightening evidence | **Signed score** with fixed economic priors | credit_score = direction × move_z (HYOAS +1, VIX return +1, NASDAQ −1, dollar +1, oil −1); >+0.75 widening, <−0.75 tightening | Sign mapping by economic prior, not estimated from data |
| 6 | Combined driver conclusion | **Weighted-average composite score** (scorecard) | Σ wᵢ·scoreᵢ ÷ Σ wᵢ, weights 3/2/2/2/1/1, clipped to ±3; >+0.5 widening, <−0.5 tightening, otherwise mixed | Composite indicator; weights set by hand |
| 7 | COVID volatility regime | Same as case 1, applied to a crisis window, plus the **peak** value | Rolling std and ratio on the payload's **weekly averages** (so 30 obs ≈ 30 weeks); maximum weekly mean | Descriptive |
| 8 | GFC volatility regime | Same as case 7 | Same, on weekly averages | Descriptive |

What was **not** done: no hypothesis tests or p-values, no regression or correlation estimates, no Granger causality, no estimated driver weights, and no forecast evaluation. All of it is **descriptive statistics plus a hand-specified rule-based scorecard**.

Two statistical caveats:
- **x_t is a sum of overlapping 21-day windows**, so consecutive values are strongly autocorrelated. A rolling std or z-score on it is not based on independent draws, so \|z\| > 2.5 is a heuristic cut-off, not a calibrated 1% tail probability.
- **Weekly averaging smooths volatility.** Rolling std on weekly means (cases 7–8) is not comparable with the daily-based figures in case 1. That's another reason the crisis ratios (4.80, 3.77) are only indicative.

## 3c. More advanced alternatives, case by case

### A problem common to every case: overlapping windows

Every case works on x_t, the 21-day change, and consecutive values of x_t share 20 of their 21 days. So a rolling std, z-score or median of x_t treats about 30 heavily dependent numbers as 30 pieces of evidence. The cheapest improvement, with no extra assumptions, is to:
- work on **daily changes** Δs_t = 100 × (S_t − S_{t−1}), which do not overlap;
- convert to the 21-day horizon at the end, by √21 scaling or by simulation.

Most of the methods below assume this.

### Case 1: Volatility regime

**Existing:** 30-observation rolling std of x_t, divided by its median over the daily window and labelled at 0.75 / 1.25 / 1.75.

**Suggested:**
- **GARCH(1,1) with Student-t errors** (or GJR/EGARCH, which let widening shocks raise volatility more than tightening shocks) on daily changes. The regime is then the current conditional volatility relative to its long-run (unconditional) level or its historical percentile.
- Or a **Markov-switching variance model** (Hamilton) with 2–3 regimes. It gives P(high-volatility regime | data up to t) directly.

**Why better:**
- The rolling std weights the last 30 observations equally and drops older ones abruptly, so the regime can flip when one old shock leaves the window. GARCH weights past shocks exponentially and reacts on the first day of a shock.
- Markov switching replaces arbitrary 0.75/1.25/1.75 cut-offs with estimated regimes and a probability, which says how confident the label is.
- Both use the full daily history, not just 6 months, so "normal" is judged against a longer baseline.

**Assumptions: stronger.** GARCH assumes a specific variance equation, an error distribution and covariance stationarity. Markov switching assumes a fixed number of regimes and constant transition probabilities. A weaker-assumption middle step is **EWMA volatility** (RiskMetrics, λ ≈ 0.94). It has no estimation and gives most of the benefit of exponential weighting.

### Case 2: Anomaly detection

**Existing:** z = x_latest ÷ σ_30, with \|z\| > 2.5 as the cut-off. It implicitly assumes x has mean 0, that σ_30 is the right scale, and that 2.5 means "rare", which would hold for independent normal draws.

**Suggested:**
1. **Standardized residuals from an AR-GARCH-t model** on daily changes: z_t = (Δs_t − predicted mean) ÷ conditional σ_t. Judge it with the fitted t-distribution, which gives a proper tail probability (p-value).
2. Or the **empirical percentile** of the latest 21-day change in the long history (or in `baa10y_benchmarks.json`), optionally with **extreme value theory** (peaks-over-threshold with a generalized Pareto distribution) to estimate how rare the extreme tail is.
3. Simplest robust option: a **median/MAD z-score** (scale = 1.4826 × MAD).

**Why better:**
- Credit-spread changes are fat-tailed, so under a normal reading \|z\| > 2.5 fires too often in crises. The overlap also makes the cut-off uncalibrated.
- Model-based residuals remove autocorrelation and volatility clustering. That gives more **power** in calm periods, where a modest move is genuinely unusual, and fewer false alarms in volatile ones.
- MAD isn't inflated by the outlier being tested, whereas a std that includes the outlier makes it look less extreme (masking).

**Assumptions:**
- Option 1 is **stronger**: a parametric model and distribution.
- Option 2 is **weaker**: non-parametric, though it assumes the history is representative. EVT adds only a tail-shape assumption.
- Option 3 is **weaker**: robust and distribution-free in spirit.

### Case 3: Analysis-window selection

**Existing:** a fixed rule picks 15 / 30 / 45 observations from the regime and z, then reports the window's median and std.

**Suggested:**
- **Change-point detection**: PELT (`ruptures`), Bayesian online change-point detection (Adams & MacKay), or a CUSUM-of-squares test for a variance break. The analysis window then starts at the last detected break, so the data decide the window length.
- Alternatively, choose the window that **minimizes out-of-sample loss** (e.g. CRPS of an empirical-quantile forecast) in a rolling backtest.
- Report a **robust scale** (MAD or IQR) alongside the std.

**Why better:**
- A fixed menu of three lengths can't match the real regime boundary. A window that straddles a break mixes two regimes and biases both the centre and the spread.
- Change-point methods come with a statistical criterion (a penalty or posterior probability) instead of a judgement call.
- The loss-based choice ties the window directly to what the window is for: forecast accuracy.

**Assumptions:**
- Change-point methods are **somewhat stronger**: they assume piecewise-stationary segments, and many implementations assume independent observations within a segment, so use daily changes.
- Loss-based selection is **weaker**: it makes no model assumption beyond the past being a guide, but it needs enough backtest origins.

### Case 4: Driver-movement summary

**Existing:** move_z = net move ÷ (std of daily moves × √n). The √n scaling is exact only if daily moves are **independent with constant variance** (a random walk).

**Suggested:**
- Replace σ√n with a **HAC / Newey-West long-run standard deviation** of the n-day sum. It allows for autocorrelation and changing variance.
- Or rank the n-day move against the **empirical distribution of historical n-day moves** for that driver (percentile or block-bootstrap z).
- For release-based macro series, measure the **surprise** (actual minus consensus) rather than the change from the previous release, where consensus data exist.

**Why better:**
- Many drivers trend or mean-revert over days (VIX mean-reverts strongly; Treasury yields trend). With positive autocorrelation, √n understates the true n-day variability and overstates move_z; with negative autocorrelation, the reverse.
- HAC and the empirical approach give z-scores that mean the same thing for every driver.

**Assumptions: weaker.** HAC drops the independence assumption, and the empirical percentile drops the normality assumption. This is a case where the better method is also the less restrictive one. The only cost is that it needs a longer history than the 21 covariate rows currently in the payload.

### Case 5: Widening / tightening evidence

**Existing:** score = a fixed economic sign × move_z, with ±0.75 cut-offs. The signs are priors and are never checked against data. Correlated drivers (HYOAS, VIX, NASDAQ largely reflect one risk-off factor) each count separately.

**Suggested:**
- **Estimate the sensitivities**: a rolling or regularized (ridge/lasso) regression of the BAA10Y daily change on same-day driver changes. Each driver's contribution is then β̂ × move, with a standard error.
- To handle collinearity, first extract a **common risk factor (PCA / dynamic factor model)** from VIX, HYOAS, NASDAQ and the dollar, and score the factor rather than each series.
- If relationships drift, use a **time-varying-parameter regression** (Kalman filter).
- For dynamics (does a VIX move lead spread changes?), use a **VAR with impulse responses**.

**Why better:**
- It tests whether each driver's sign and size actually hold in the data, and gives standard errors, so "evidence" becomes measurable.
- The factor approach removes double counting statistically rather than by hand-written rules.
- Contributions are in basis points of spread change, which is more interpretable than unitless scores.

**Assumptions: stronger.** Linearity; stable (or slowly drifting) coefficients; enough data for the number of drivers. Reading β̂ as an effect would also need exogeneity, which these series don't satisfy, so results stay **associative**, as the prompts already require. Regularization and factor extraction reduce, but don't remove, the risk of overfitting.

### Case 6: Combined driver conclusion

**Existing:** a weighted average of scores with hand-set weights (3/2/2/2/1/1), capped at ±3, with ±0.5 cut-offs. The weights are never validated, and the "signal" has no measured accuracy.

**Suggested:**
- Learn the combination for the actual decision target:
  - **logistic regression** of 1{next 21-day change > 0}, or of the shock event 1{> +20 bp}, on the driver scores or the factor;
  - or **quantile regression** of the next 21-day change on them.
- Fit on a training window and evaluate **out of sample** (Brier score / CRPS, a reliability diagram, and a Diebold-Mariano test against the hand-weighted score).
- A simpler validated option: keep the scorecard but choose its weights and cut-offs by cross-validation.

**Why better:**
- The output becomes a **calibrated probability** or quantile, matching the agent's own output schemas, instead of an uncalibrated label.
- It can be tested formally, so you learn whether the driver evidence adds anything over the model forecast.
- Estimated weights account for correlation between drivers automatically.

**Assumptions: stronger** (functional form, stationarity of the relationship, enough independent events). Note that 21-day outcomes overlap, so the effective sample is small: use non-overlapping origins or HAC standard errors, and keep the model sparse. The hand-weighted scorecard assumes less but cannot be shown to work.

### Cases 7–8: COVID and GFC volatility regime

**Existing:** rolling std and ratio on **weekly averages** inside a chosen crisis window, plus the peak.

**Suggested:**
- Use **daily** data (simply set `as_of` inside the crisis; no new assumption).
- Date the crisis with a **variance change-point test**: ICSS (Inclán–Tiao) or its Kokoszka–Leipus variant, which is robust to GARCH effects.
- Or use **smoothed probabilities from the Markov-switching model** in case 1.
- Then compare the crises on **peak conditional volatility, time spent in the high-volatility regime, and the half-life of the volatility decay** (from GARCH persistence α + β).

**Why better:**
- Averaging to weekly smooths away exactly the daily spikes that define a crisis, so "30 observations" silently meant 30 weeks.
- A user-chosen window (Feb–Dec 2020, Sep 2008–Jun 2009) builds in the answer. A break test or regime model finds the start and end from the data.
- Duration and decay speed say more about stress than a single ratio, and are comparable across the two crises.

**Assumptions:**
- Using daily data adds **no** assumption.
- ICSS (original) is **stronger** (independent normal data); the Kokoszka–Leipus version is **weaker** (allows dependence).
- Markov switching and GARCH are **stronger**, as in case 1.

### Summary

| # | Existing | Suggested | Main gain | Stronger assumptions? |
|---|---|---|---|---|
| 1 | Rolling std ratio, fixed cut-offs | GARCH-t / Markov-switching (EWMA as a simple step) | Reacts faster; data-driven regimes with a probability | **Yes** (EWMA: no) |
| 2 | z = x ÷ σ₃₀, cut-off 2.5 | AR-GARCH-t residual p-value; empirical percentile / EVT; MAD z | Calibrated tail probability; more power in calm periods; no masking | GARCH: **yes**; empirical/MAD: **no, weaker** |
| 3 | 15/30/45 rule | Change-point detection; loss-minimizing window | Window matches real regime breaks | Change-point: **somewhat**; loss-based: **no** |
| 4 | net ÷ (σ√n) | HAC long-run std; empirical n-day percentile | Valid under autocorrelation; comparable across drivers | **No, weaker** |
| 5 | Fixed sign × z | Regression / factor model / TVP regression | Tested signs, bp contributions, no double counting | **Yes** |
| 6 | Hand-weighted average | Logistic / quantile regression, validated out of sample | Calibrated, testable signal | **Yes** |
| 7–8 | Weekly-mean rolling std in a chosen window | Daily data + variance change-point test or regime probabilities; duration and half-life | Data-dated crises; no smoothing | Daily data: **no**; ICSS-KL: **no**; MS/GARCH: **yes** |

**Suggested order of work:** do the assumption-free fixes first:
1. daily changes instead of overlapping 21-day sums;
2. daily crisis data;
3. HAC or empirical z-scores (case 4);
4. empirical percentile / MAD (case 2);
5. EWMA volatility (case 1).

Then add model-based methods (GARCH, regression / factor scoring, validated logistic combination) where they can be checked out of sample. To make the agent use any of these, put the code in the skills' `references/` patterns so that `run_code` runs it. Packages such as `arch` (GARCH), `ruptures` (change points) and `statsmodels` (Markov switching, HAC, quantile regression) may need installing in the E2B sandbox.

## 4. How to word it accurately (suggested)

- Replace "8/8 cases completed" with "8/8 prompts returned a structured answer without errors". **Or** re-run Test 3 on the current code (code execution + skills attached) and report checked numbers.
- "2 skill families" is the **intended** design (`statistical-analysis`, `credit-driver-analysis`). In the run behind the post, neither skill was attached.
- "COVID + GFC coverage" is a descriptive regime label from weekly averages, not a crisis forecast.
- Impact line: "organizes market diagnostics and credit-driver evidence into drafts for analyst review" is fair. "Drafts for review" is accurate precisely because the numbers need checking.

## 5. To make the result defensible

1. Re-run Test 3 with the current `build_baa10y_multitask_news_config` (it now includes `run_code` + skills; needs `E2B_API_KEY`).
2. Turn on Langfuse (`enable_langfuse_tracing=True`) so the trace shows which skills were loaded and which code ran.
3. Add checks to cell 11: assert each answer's regime, z and window against a deterministic Python implementation of the skill patterns (as recomputed above), rather than just "no exception".
4. Give COVID and GFC an explicit `as_of` inside the crisis (for example 2020-04-30, 2009-03-31), so the payload's **daily** window covers the crisis rather than weekly averages.
5. Increase `covariate_history` rows (currently 21) if 30- or 45-observation driver windows should be possible.
