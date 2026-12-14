"""Fast heteroscedastic regression forecaster for BAA10Y spread changes.

:class:`LocationScalePredictor` models the h-day spread change as

    y(t -> t+h) = mu(x_t) + sigma(x_t) * z

where ``mu`` is a ridge regression, ``log sigma^2`` is a second ridge regression
on the log squared residuals (one feasible-GLS refinement of ``mu``), and ``z``
follows the empirical distribution of the standardized training residuals, so
fat tails come from the data rather than from a Normal assumption. The features
``x_t`` are the last h-day change, log realized volatility of daily changes, and
the requested covariates (as known at ``t``). A covariate can therefore move the
median, widen or narrow the interval, or both.

It refits at every origin in milliseconds, which is what makes the signal
validation gate (``signal_agent/validation_gate.py``) affordable: hundreds of
weekly origins times several candidate signals. It is a screening model, not a
leaderboard entry.

Leak safety: the harness hands the predictor a cut-off-scoped context; training
pairs use only targets whose end date is inside it (``build_design``).
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
from aieng.forecasting.data.context import ForecastContext
from aieng.forecasting.evaluation.prediction import STANDARD_QUANTILES, ContinuousForecast, Prediction
from aieng.forecasting.evaluation.predictor import Predictor
from aieng.forecasting.evaluation.task import ForecastingTask


MIN_TRAIN_ROWS = 250
_LOG_EPS = 1.0  # bp^2 floor inside log(residual^2): many h-day changes are exactly 0


def _ns(values: pd.Series) -> pd.Series:
    """Datetimes at one resolution: merge_asof refuses to join microsecond and nanosecond keys."""
    return pd.to_datetime(values).astype("datetime64[ns]")


def build_design(
    target: pd.DataFrame,
    daily_change: pd.DataFrame,
    covariates: dict[str, pd.DataFrame],
    horizon: int,
    vol_window: int = 21,
) -> pd.DataFrame:
    """One row per target date t: features known at t and ``y_fwd`` = the change from t to t+h.

    ``target`` is the trailing h-day change series (bp). ``y_fwd`` at t is the
    target value h rows later, so it is missing for the last h rows: those
    changes end after the newest observation and cannot be trained on.
    """
    frame = target[["timestamp", "value"]].copy()
    frame["timestamp"] = _ns(frame["timestamp"])
    frame = frame.sort_values("timestamp").reset_index(drop=True).rename(columns={"value": "y_lag"})
    frame["y_fwd"] = frame["y_lag"].shift(-horizon)

    daily = daily_change[["timestamp", "value"]].copy()
    daily["timestamp"] = _ns(daily["timestamp"])
    daily = daily.sort_values("timestamp")
    daily["log_vol"] = np.log(daily["value"].rolling(vol_window, min_periods=vol_window // 2).std() + 0.5)
    frame = pd.merge_asof(frame, daily[["timestamp", "log_vol"]], on="timestamp", direction="backward")

    for cov_id, cov in covariates.items():
        c = cov[["timestamp", "value"]].copy()
        c["timestamp"] = _ns(c["timestamp"])
        c = c.sort_values("timestamp").rename(columns={"value": cov_id})
        frame = pd.merge_asof(frame, c, on="timestamp", direction="backward")
    return frame


def _ridge(a: np.ndarray, y: np.ndarray, alpha: float, w: np.ndarray | None = None) -> np.ndarray:
    """Weighted ridge with an unpenalized intercept (column 0)."""
    w = np.ones(len(y)) if w is None else w
    aw = a * w[:, None]
    pen = alpha * np.eye(a.shape[1])
    pen[0, 0] = 0.0
    return np.linalg.solve(a.T @ aw + pen, aw.T @ y)


def fit_location_scale(
    x: np.ndarray, y: np.ndarray, x_new: np.ndarray, ridge: float = 1.0, clip: float = 5.0
) -> tuple[float, float, np.ndarray]:
    """Fit on (x, y); return (mu, sigma) at ``x_new`` and the standardized training residuals."""
    mean, std = x.mean(axis=0), x.std(axis=0)
    std[std == 0] = 1.0

    def design(m: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones(len(m)), np.clip((m - mean) / std, -clip, clip)])

    a, a_new = design(x), design(x_new.reshape(1, -1))
    beta = _ridge(a, y, ridge)
    for _ in range(2):  # scale fit, then one weighted refit of the location
        resid = y - a @ beta
        gamma = _ridge(a, np.log(resid**2 + _LOG_EPS), ridge)
        sigma = np.exp(0.5 * (a @ gamma))
        beta = _ridge(a, y, ridge, w=1.0 / sigma**2)
    resid = y - a @ beta
    z = resid / sigma
    return float((a_new @ beta)[0]), float(np.exp(0.5 * (a_new @ gamma))[0]), z


class LocationScalePredictor(Predictor):
    """Heteroscedastic ridge forecaster with empirical residual quantiles.

    Parameters
    ----------
    covariate_series_ids :
        Covariates fetched from the context and used as features at their
        latest value known at t.
    vol_series_id :
        Daily spread-change series used for the realized-volatility feature.
    label :
        Suffix for ``predictor_id`` so several variants can share a cache.
    """

    def __init__(
        self,
        covariate_series_ids: list[str] | None = None,
        *,
        vol_series_id: str = "baa10y_change_1b",
        vol_window: int = 21,
        ridge: float = 1.0,
        label: str = "",
    ) -> None:
        self._covariate_series_ids = list(covariate_series_ids or [])
        self._vol_series_id = vol_series_id
        self._vol_window = vol_window
        self._ridge = ridge
        self._label = label

    @property
    def predictor_id(self) -> str:
        return f"baa10y_locscale_{self._label}" if self._label else "baa10y_locscale"

    def predict(self, task: ForecastingTask, context: ForecastContext) -> list[Prediction]:
        h = task.horizon
        frame = build_design(
            context.get_series(task.target_series_id),
            context.get_series(self._vol_series_id),
            {c: context.get_series(c) for c in self._covariate_series_ids},
            horizon=h,
            vol_window=self._vol_window,
        )
        features = ["y_lag", "log_vol", *self._covariate_series_ids]
        now = frame.iloc[-1]
        if now[features].isna().any():
            raise ValueError(f"Features missing at the origin {now['timestamp'].date()}: {features}")
        train = frame.dropna(subset=[*features, "y_fwd"])
        if len(train) < MIN_TRAIN_ROWS:
            raise ValueError(f"Only {len(train)} training rows (need {MIN_TRAIN_ROWS}).")
        mu, sigma, z = fit_location_scale(
            train[features].to_numpy(float),
            train["y_fwd"].to_numpy(float),
            now[features].to_numpy(float),
            ridge=self._ridge,
        )
        quantiles = {q: mu + sigma * float(np.quantile(z, q)) for q in STANDARD_QUANTILES}
        offset = pd.tseries.frequencies.to_offset(task.frequency)
        return [
            Prediction(
                predictor_id=self.predictor_id,
                task_id=task.task_id,
                issued_at=datetime.now(tz=timezone.utc).replace(tzinfo=None),
                as_of=context.as_of,
                forecast_date=(pd.Timestamp(context.as_of) + offset * h).to_pydatetime(),
                payload=ContinuousForecast(point_forecast=quantiles[0.5], quantiles=quantiles),
                metadata={"covariates": self._covariate_series_ids, "sigma": sigma, "n_train": len(train)},
            )
        ]
