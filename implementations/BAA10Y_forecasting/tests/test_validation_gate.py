"""Tests for the signal validation gate and its location-scale forecaster.

These need ``aieng.forecasting``, so run them in the repo-root environment, from
``implementations/BAA10Y_forecasting``::

    ../../.venv/Scripts/python.exe -m pytest tests/test_validation_gate.py

(In the BAA10Y environment they are skipped.)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


pytest.importorskip("aieng.forecasting")

from predictors.location_scale import build_design, fit_location_scale  # noqa: E402
from signal_agent.validation_gate import GateConfig, decide_verdict, regime_lead, volatility_regime  # noqa: E402


def test_scale_follows_a_covariate_that_drives_volatility() -> None:
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 1, size=(4000, 1))
    scale = 8.0 * np.exp(1.6 * x[:, 0])  # bp; log-linear in x, as the model assumes
    y = 2.0 + rng.standard_t(5, size=4000) * scale
    mu_lo, sig_lo, z = fit_location_scale(x, y, np.array([0.05]))
    mu_hi, sig_hi, _ = fit_location_scale(x, y, np.array([0.95]))
    assert sig_hi / sig_lo == pytest.approx(np.exp(1.6 * 0.9), rel=0.15)
    assert mu_lo == pytest.approx(2.0, abs=1.0)
    # Standardized residuals carry the fat tails, so the 90% band covers about 90% of new draws.
    lo, hi = np.quantile(z, [0.05, 0.95])
    new = 2.0 + rng.standard_t(5, size=20000) * 8.0 * np.exp(1.6 * 0.95)
    covered = ((new >= mu_hi + sig_hi * lo) & (new <= mu_hi + sig_hi * hi)).mean()
    assert covered == pytest.approx(0.90, abs=0.04)


def test_design_never_trains_on_changes_that_end_after_the_newest_observation() -> None:
    days = pd.bdate_range("2020-01-01", periods=60)
    target = pd.DataFrame({"timestamp": days, "value": np.arange(60.0)})
    frame = build_design(target, target, {}, horizon=5)
    assert frame["y_fwd"].tail(5).isna().all()
    assert frame["y_fwd"].iloc[10] == target["value"].iloc[15]


def test_regime_label_is_causal() -> None:
    rng = np.random.default_rng(0)
    change = pd.Series(
        rng.normal(0, 1, 1500) * np.r_[np.ones(1000), 3 * np.ones(500)],
        index=pd.bdate_range("2010-01-01", periods=1500),
    )
    full = volatility_regime(change)
    prefix = volatility_regime(change.iloc[:1100])
    pd.testing.assert_frame_equal(full.iloc[:1100], prefix)
    assert full["stress"].iloc[1050:1100].all()  # the tripled volatility is flagged once 30 days are in


def test_lead_test_rewards_anticipation_not_echoes_of_current_volatility() -> None:
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2005-01-03", periods=3000)
    # Volatility switches regime every ~100 days; the "leading" signal announces each switch 21 days early.
    level = np.repeat(rng.choice([1.0, 3.0], size=31), 100)[:3000]
    change = pd.Series(rng.normal(0, 1, 3000) * level, index=days)
    origins = days[800:2900:5]
    leading = pd.Series(np.r_[level[21:], np.full(21, level[-1])], index=days)[origins]
    echo = change.rolling(30).std()[origins]
    cfg = GateConfig(n_boot=300)
    lead = regime_lead(leading, change, expected_sign=1, cfg=cfg)
    assert lead["ci"][0] > 0.2
    assert lead["stress_onset_auc"] > 0.7
    assert abs(regime_lead(echo, change, expected_sign=1, cfg=cfg)["incremental_vol_rank_corr"]) < 0.15


def _lift(point: float, lo: float, hi: float) -> dict:
    return {"lift_pct": point, "ci_pct": [lo, hi]}


@pytest.mark.parametrize(
    ("crps", "lead_ci", "active", "verdict"),
    [
        ({5: _lift(3, 1, 5), 21: _lift(0, -1, 1)}, None, True, "keep"),
        ({5: _lift(3, 1, 5), 21: _lift(-3, -5, -1)}, None, True, "revise"),  # helps one horizon, hurts another
        ({5: _lift(-3, -5, -1), 21: _lift(0, -1, 1)}, None, True, "drop"),
        ({5: _lift(-1, -3, 1), 21: _lift(-1, -3, 1)}, [0.05, 0.3], True, "revise"),  # leads vol, no CRPS gain
        ({5: _lift(-1, -3, 1), 21: _lift(-1, -3, 1)}, [-0.1, 0.2], True, "drop"),
        ({5: _lift(1, -1, 3), 21: _lift(0, -1, 1)}, None, True, "revise"),  # positive but noisy
        ({5: _lift(5, 2, 8), 21: _lift(5, 2, 8)}, None, False, "revise"),  # inactive: no verdict either way
    ],
)
def test_verdict_rules(crps: dict, lead_ci: list | None, active: bool, verdict: str) -> None:
    lead = {"ci": lead_ci} if lead_ci else {"note": "n/a"}
    assert decide_verdict(crps, lead, active)[0] == verdict
