"""Signal validation gate: out-of-sample keep / drop / revise verdicts for discovered signals.

The signal-discovery agent proposes specs using documents published before its
cut-off. The gate judges them on what happened **after** that cut-off, in two ways:

1. **CRPS lift.** For each horizon, a baseline forecaster (market covariates only)
   and the same forecaster plus one signal are backtested over weekly origins in
   the held-out window. Lift = (CRPS_base - CRPS_signal) / CRPS_base, with a paired
   moving-block bootstrap interval (forward windows overlap and volatility clusters).
2. **Volatility-regime lead.** Does the signal anticipate *changes* in spread
   volatility beyond what current volatility already says? Rank correlation of the
   signal (times its expected sign) with next-month realized volatility after
   regressing out current volatility, and the AUC for the onset of a stress regime
   (the realized-volatility ratio of ``driverAnalysis.md``) within a month.

Verdicts (:func:`decide_verdict`): **keep** when the CRPS lift is reliably positive at
some horizon and reliably negative at none; **drop** when it is reliably negative and
never reliably positive, or never positive and with no volatility lead; **revise**
(send back to the agent) otherwise, including signals inactive in the window.
:func:`feedback_for_agent` turns a report into the agent's next-round brief.

Runs in the repo-root environment (``aieng.forecasting``, Darts) and reads signals
that ``build_signal_series.py`` built in the BAA10Y environment; missing ones are built
first through that environment's interpreter. Usage, from
``implementations/BAA10Y_forecasting``::

    ../../.venv/Scripts/python.exe -m signal_agent.validation_gate --specs <run.json>

See ``signalDiscoveryAgentDesc.md`` section 8.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


_PKG_DIR = Path(__file__).resolve().parents[1]  # implementations/BAA10Y_forecasting
for _p in (_PKG_DIR.parent, _PKG_DIR, _PKG_DIR / "src"):  # package, its flat modules (hyoas_proxy), RAG src
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from baa10y_forecasting.rag.signal_specs import SignalSpecSet, series_id_for  # noqa: E402

from .rag_client import default_worker_python  # noqa: E402


PROTECTED_EVAL_START = date(2026, 1, 1)  # baa10y_eval_2026.yaml: never spent by the gate
DEFAULT_WINDOW_END = date(2025, 12, 31)
DEFAULT_BASE_COVARIATES = ("vix_level_l1b", "ust10y_level_l1b", "ust2y10y_spread_l1b")
REGIME_VOL_WINDOW = 30  # daily changes per realized-volatility estimate (driverAnalysis.md)
REGIME_MEDIAN_WINDOW = 756  # trailing ~3 years for the "normal" volatility level
STRESS_RATIO = 1.25  # ratio >= 1.25 is "elevated" or "extreme"
LEAD_HORIZON = 21  # business days ahead for the volatility-lead test
MIN_ACTIVE_SHARE = 0.02  # a signal must differ from its most common value at >= 2% of origins


@dataclass
class GateConfig:
    """How the gate tests a spec set. Dates default from the spec set's cut-off."""

    window_start: date | None = None
    window_end: date = DEFAULT_WINDOW_END
    horizons: tuple[int, ...] = (5, 21)
    stride: int = 5
    base_covariates: tuple[str, ...] = DEFAULT_BASE_COVARIATES
    model: str = "location_scale"  # or "lightgbm" (slow: use stride >= 21)
    ci_level: float = 0.90
    n_boot: int = 2000
    seed: int = 0
    h41_rag_dir: Path | None = None
    allow_protected_window: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


# -- statistics -------------------------------------------------------------------


def volatility_regime(daily_change: pd.Series) -> pd.DataFrame:
    """Causal volatility regime per business day (``daily_change`` in bp, indexed by date).

    ``vol`` is the std of the last 30 daily changes; ``ratio`` divides it by the
    median ``vol`` of the trailing ~3 years; labels follow driverAnalysis.md
    (< 0.75 low, < 1.25 normal, < 1.75 elevated, else extreme).
    """
    vol = daily_change.rolling(REGIME_VOL_WINDOW, min_periods=REGIME_VOL_WINDOW).std()
    ratio = vol / vol.rolling(REGIME_MEDIAN_WINDOW, min_periods=126).median()
    label = pd.cut(ratio, [-np.inf, 0.75, 1.25, 1.75, np.inf], labels=["low", "normal", "elevated", "extreme"])
    return pd.DataFrame({"vol": vol, "ratio": ratio, "label": label, "stress": ratio >= STRESS_RATIO})


def block_bootstrap_ci(
    n: int, stat: Callable[[np.ndarray], float], block: int, n_boot: int, level: float, seed: int = 0
) -> tuple[float, float]:
    """Moving-block bootstrap percentile interval of ``stat(indices)`` for a series of length ``n``."""
    rng = np.random.default_rng(seed)
    block = max(1, min(block, n))
    n_blocks = math.ceil(n / block)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n - block + 1, size=n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        draws[b] = stat(idx)
    draws = draws[np.isfinite(draws)]
    if draws.size == 0:
        return float("nan"), float("nan")
    tail = (1.0 - level) / 2.0
    return float(np.quantile(draws, tail)), float(np.quantile(draws, 1.0 - tail))


def crps_lift(base: np.ndarray, with_signal: np.ndarray, block: int, cfg: GateConfig) -> dict[str, Any]:
    """Relative CRPS improvement of ``with_signal`` over ``base`` on paired origins (positive = better)."""

    def stat(idx: np.ndarray) -> float:
        return float((base[idx].mean() - with_signal[idx].mean()) / base[idx].mean())

    lo, hi = block_bootstrap_ci(len(base), stat, block, cfg.n_boot, cfg.ci_level, cfg.seed)
    return {
        "n_origins": len(base),
        "crps_base": round(float(base.mean()), 4),
        "crps_signal": round(float(with_signal.mean()), 4),
        "lift_pct": round(100 * stat(np.arange(len(base))), 2),
        "ci_pct": [round(100 * lo, 2), round(100 * hi, 2)],
        "bootstrap_block": block,
    }


def _rank_auc(score: np.ndarray, event: np.ndarray) -> float:
    pos, neg = int(event.sum()), int((~event).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = pd.Series(score).rank().to_numpy()
    return float((ranks[event].sum() - pos * (pos + 1) / 2) / (pos * neg))


def regime_lead(
    signal_at_origin: pd.Series, daily_change: pd.Series, expected_sign: int, cfg: GateConfig
) -> dict[str, Any]:
    """Test whether the signal anticipates next-month volatility beyond current volatility.

    ``signal_at_origin`` is indexed by origin date (the value the model saw).
    """
    regime = volatility_regime(daily_change)
    days = daily_change.index
    rows = []
    for origin, value in signal_at_origin.items():
        p = days.searchsorted(origin, side="right")  # first day after the origin
        if p < REGIME_VOL_WINDOW or p + LEAD_HORIZON > len(days):
            continue
        future = daily_change.iloc[p : p + LEAD_HORIZON]
        now = regime.iloc[p - 1]
        rows.append(
            {
                "s": expected_sign * value,
                "log_vol_now": math.log(now["vol"] + 0.5),
                "log_vol_next": math.log(float(future.std()) + 0.5),
                "calm_now": not bool(now["stress"]),
                "onset": bool(regime["stress"].iloc[p : p + LEAD_HORIZON].any()),
            }
        )
    frame = pd.DataFrame(rows).dropna()
    if len(frame) < 26 or frame["s"].nunique() < 2:
        return {"n": len(frame), "note": "too few usable origins or a constant signal"}

    slope, intercept = np.polyfit(frame["log_vol_now"], frame["log_vol_next"], 1)
    resid = (frame["log_vol_next"] - (intercept + slope * frame["log_vol_now"])).to_numpy()
    s = frame["s"].to_numpy()

    def corr(idx: np.ndarray) -> float:
        return float(pd.Series(s[idx]).corr(pd.Series(resid[idx]), method="spearman"))

    block = max(4, math.ceil(2 * LEAD_HORIZON / cfg.stride))
    lo, hi = block_bootstrap_ci(len(frame), corr, block, cfg.n_boot, cfg.ci_level, cfg.seed)
    calm = frame[frame["calm_now"]]
    return {
        "n": len(frame),
        "incremental_vol_rank_corr": round(corr(np.arange(len(frame))), 3),
        "ci": [round(lo, 3), round(hi, 3)],
        "stress_onset_auc": round(_rank_auc(calm["s"].to_numpy(), calm["onset"].to_numpy()), 3),
        "n_calm_origins": len(calm),
        "n_onsets": int(calm["onset"].sum()),
    }


def activity(signal_at_origin: pd.Series) -> dict[str, Any]:
    """Is the signal alive in the window? Share of origins away from its most common value."""
    values = signal_at_origin.dropna()
    if values.empty:
        return {"active": False, "share_non_mode": 0.0, "n_distinct": 0}
    share = 1.0 - float(values.value_counts(normalize=True).iloc[0])
    return {
        "active": share >= MIN_ACTIVE_SHARE,
        "share_non_mode": round(share, 3),
        "n_distinct": int(values.nunique()),
    }


def decide_verdict(  # noqa: PLR0911 -- one return per rule reads clearer than a table
    crps: dict[int, dict[str, Any]], lead: dict[str, Any], active: bool
) -> tuple[str, str]:
    """Keep / drop / revise from the per-horizon CRPS lifts and the volatility lead.

    "Reliably" means the bootstrap interval excludes zero.
    """
    if not active:
        return "revise", "The signal barely moved in the held-out window, so it could not be judged."
    helps = [h for h, c in crps.items() if c["ci_pct"][0] > 0]
    hurts = [h for h, c in crps.items() if c["ci_pct"][1] < 0]
    leads = bool(lead.get("ci")) and lead["ci"][0] > 0
    if helps and not hurts:
        return "keep", f"CRPS improved reliably at horizon(s) {helps} and got reliably worse at none."
    if hurts and not helps:
        return "drop", f"CRPS got reliably worse at horizon(s) {hurts}."
    if helps and hurts:
        return "revise", f"CRPS improved at {helps} but got worse at {hurts}; the signal may suit one horizon only."
    if leads:
        return "revise", (
            "It anticipates next-month spread volatility beyond current volatility, but the forecaster did not "
            "turn that into a reliable CRPS gain; a different transform (e.g. zscore_52w or active_indicator) "
            "may expose it better."
        )
    if all(c["lift_pct"] <= 0 for c in crps.values()):
        return "drop", "No CRPS gain at any horizon and no volatility lead."
    return "revise", "CRPS lift is positive but too small or noisy to trust."


# -- running the gate ----------------------------------------------------------------


def load_spec_set(path: Path) -> SignalSpecSet:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return SignalSpecSet.model_validate(payload.get("spec_set", payload))


def _signals_dir(h41_rag_dir: Path | None) -> Path:
    from BAA10Y_forecasting.data import DEFAULT_H41_RAG_CACHE_DIR, _as_absolute_cache  # noqa: PLC0415

    base = _as_absolute_cache(h41_rag_dir or DEFAULT_H41_RAG_CACHE_DIR)
    if base is None:
        raise RuntimeError("Could not resolve the H.4.1 cache directory.")
    return base / "signals"


def ensure_signals_built(spec_set: SignalSpecSet, specs_path: Path, h41_rag_dir: Path | None) -> Path:
    """Build (in the BAA10Y environment) any signal whose manifest entry is missing or stale."""
    out_dir = _signals_dir(h41_rag_dir)
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    stale = [
        s.name
        for s in spec_set.specs
        if manifest.get(series_id_for(s.name), {}).get("spec") != s.model_dump(mode="json")
    ]
    if stale:
        print(f"Building {len(stale)} signal(s) first: {', '.join(stale)}", flush=True)
        script = _PKG_DIR / "src" / "baa10y_forecasting" / "rag" / "build_signal_series.py"
        subprocess.run(
            [str(default_worker_python()), str(script), "--specs", str(specs_path), "--out-dir", str(out_dir)],
            check=True,
        )
    return out_dir


def _signal_start(out_dir: Path, spec_set: SignalSpecSet) -> pd.Timestamp:
    starts = []
    for spec in spec_set.specs:
        frame = pd.read_parquet(out_dir / f"signal_{spec.name}.parquet")
        starts.append(pd.to_datetime(frame["timestamp"]).min())
    return max(starts)


def _make_predictor(cfg: GateConfig, covariates: list[str], label: str) -> Any:
    if cfg.model == "location_scale":
        from BAA10Y_forecasting.predictors import LocationScalePredictor  # noqa: PLC0415

        return LocationScalePredictor(covariates, label=label)
    if cfg.model == "lightgbm":
        from aieng.forecasting.methods import DartsLightGBMPredictor  # noqa: PLC0415

        return DartsLightGBMPredictor(
            lags=5,
            lags_past_covariates=5,
            covariate_series_ids=covariates,
            num_samples=100,
            lgbm_kwargs={"num_threads": 3, "verbosity": -1},
        )
    raise ValueError(f"Unknown gate model {cfg.model!r}")


def _scores_by_origin(result: Any) -> pd.Series:
    return pd.Series(result.scores, index=pd.to_datetime([p.as_of for p in result.predictions])).sort_index()


def _at_origins(series: pd.DataFrame, origins: pd.DatetimeIndex) -> pd.Series:
    """Return the latest value known at each origin (what a forecaster saw)."""
    frame = series[["timestamp", "value"]].copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"]).astype("datetime64[ns]")
    keys = pd.DataFrame({"timestamp": pd.DatetimeIndex(origins).astype("datetime64[ns]")})
    joined = pd.merge_asof(keys, frame.sort_values("timestamp"), on="timestamp", direction="backward")
    return joined.set_index("timestamp")["value"]


def run_gate(specs_path: Path, cfg: GateConfig | None = None, out_dir: Path | None = None) -> dict[str, Any]:  # noqa: PLR0915
    """Test every signal in a spec set (or discovery-run record); write and return the report."""
    from aieng.forecasting.evaluation import BacktestSpec, backtest  # noqa: PLC0415
    from aieng.forecasting.evaluation.task import ForecastingTask  # noqa: PLC0415
    from BAA10Y_forecasting.data import build_baa10y_multivariate_service  # noqa: PLC0415

    cfg = cfg or GateConfig()
    specs_path = Path(specs_path)
    spec_set = load_spec_set(specs_path)
    start = cfg.window_start or (pd.Timestamp(spec_set.cutoff) + pd.offsets.BDay(1)).date()
    if start <= spec_set.cutoff:
        raise ValueError(f"The gate window must start after the discovery cut-off {spec_set.cutoff}.")
    if cfg.window_end >= PROTECTED_EVAL_START and not cfg.allow_protected_window:
        raise ValueError(f"window_end {cfg.window_end} reaches the protected {PROTECTED_EVAL_START.year} eval.")

    signals_dir = ensure_signals_built(spec_set, specs_path, cfg.h41_rag_dir)
    train_start = _signal_start(signals_dir, spec_set)
    signal_ids = [series_id_for(s.name) for s in spec_set.specs]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        svc = build_baa10y_multivariate_service(
            windows=tuple(sorted({1, *cfg.horizons})),
            covariate_series_ids=[*cfg.base_covariates, *signal_ids],
            h41_rag_cache_dir=cfg.h41_rag_dir,
            start=train_start.strftime("%Y-%m-%d"),
        )
    registered = set(svc.series_ids)
    missing = [s for s in signal_ids if s not in registered]
    if missing:
        raise RuntimeError(f"Signals not registered by data.py: {missing}")
    base_covs = [c for c in cfg.base_covariates if c in registered]

    now = datetime(2100, 1, 1)
    daily = svc.get_series("baa10y_change_1b", as_of=now)
    daily_change = daily.assign(timestamp=pd.to_datetime(daily["timestamp"])).set_index("timestamp")["value"]

    scores: dict[int, dict[str, pd.Series]] = {}
    for h in cfg.horizons:
        task = ForecastingTask(
            task_id=f"baa10y_change_{h}b",
            target_series_id=f"baa10y_change_{h}b",
            horizon=h,
            horizons=[h],
            frequency="B",
            description=f"BAA10Y spread change over {h} business days (bp).",
        )
        spec = BacktestSpec(
            task=task,
            start=datetime.combine(start, datetime.min.time()),
            end=datetime.combine(cfg.window_end, datetime.min.time()),
            stride=cfg.stride,
            warmup=250,
        )
        scores[h] = {}
        for label, covs in [("base", base_covs), *[(sid, [*base_covs, sid]) for sid in signal_ids]]:
            print(f"  h={h:<3} {label} ...", flush=True)
            result = backtest(_make_predictor(cfg, covs, label), spec, svc, max_retries=0, retry_delay=0.0)
            scores[h][label] = _scores_by_origin(result)

    entries = []
    for spec, sid in zip(spec_set.specs, signal_ids, strict=True):
        crps: dict[int, dict[str, Any]] = {}
        for h in cfg.horizons:
            paired = pd.concat([scores[h]["base"], scores[h][sid]], axis=1, join="inner").dropna()
            block = max(4, math.ceil(2 * h / cfg.stride))
            crps[h] = crps_lift(paired.iloc[:, 0].to_numpy(), paired.iloc[:, 1].to_numpy(), block, cfg)
            stress = volatility_regime(daily_change)["stress"].reindex(paired.index, method="ffill").fillna(False)
            if stress.sum() >= 10:
                sub = paired[stress.to_numpy()]
                crps[h]["lift_pct_in_stress_origins"] = round(
                    100 * float((sub.iloc[:, 0].mean() - sub.iloc[:, 1].mean()) / sub.iloc[:, 0].mean()), 2
                )
                crps[h]["n_stress_origins"] = int(stress.sum())
        origins = scores[cfg.horizons[0]]["base"].index
        at_origin = _at_origins(svc.get_series(sid, as_of=now), origins)
        act = activity(at_origin)
        lead = regime_lead(at_origin.dropna(), daily_change, spec.expected_sign, cfg)
        verdict, reason = decide_verdict(crps, lead, act["active"])
        entries.append(
            {
                "name": spec.name,
                "series_id": sid,
                "verdict": verdict,
                "reason": reason,
                "hypothesis": spec.hypothesis,
                "expected_sign": spec.expected_sign,
                "transform": spec.transform,
                "activity": act,
                "crps": {str(h): v for h, v in crps.items()},
                "regime_lead": lead,
            }
        )

    report = {
        "gate": {
            "specs_file": str(specs_path),
            "discovery_cutoff": spec_set.cutoff.isoformat(),
            "window": [start.isoformat(), cfg.window_end.isoformat()],
            "train_start": train_start.date().isoformat(),
            "horizons": list(cfg.horizons),
            "stride": cfg.stride,
            "model": cfg.model,
            "base_covariates": base_covs,
            "ci_level": cfg.ci_level,
            "n_tests": len(signal_ids) * len(cfg.horizons),
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "note": (
                "Out-of-sample relative to the discovery cut-off. With several signals and horizons, one "
                "'keep' can still be luck: confirm kept signals on a later window before relying on them."
            ),
        },
        "baseline_crps": {str(h): round(float(scores[h]["base"].mean()), 4) for h in cfg.horizons},
        "signals": entries,
    }
    out_dir = out_dir or specs_path.parent
    stem = f"gate_{spec_set.cutoff.isoformat()}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}"
    report["gate"]["report_file"] = str(out_dir / f"{stem}.json")
    (out_dir / f"{stem}.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (out_dir / f"{stem}.md").write_text(render_markdown(report), encoding="utf-8")
    return report


# -- outputs -----------------------------------------------------------------------------


def render_markdown(report: dict[str, Any]) -> str:
    g = report["gate"]
    lines = [
        f"# Signal validation gate: discovery cut-off {g['discovery_cutoff']}",
        "",
        f"Held-out window {g['window'][0]} to {g['window'][1]}, weekly origins (stride {g['stride']}), "
        f"model `{g['model']}`, training from {g['train_start']}, baseline covariates "
        f"{', '.join(g['base_covariates']) or 'none'}. Intervals: {int(100 * g['ci_level'])}% block bootstrap.",
        "",
        "Baseline CRPS (bp): " + ", ".join(f"h={h}: {v}" for h, v in report["baseline_crps"].items()),
        "",
        "| Signal | Verdict | "
        + " | ".join(f"CRPS lift h={h} (CI)" for h in g["horizons"])
        + " | Vol lead (CI) | Reason |",
        "|---|---|" + "---|" * len(g["horizons"]) + "---|---|",
    ]
    for e in report["signals"]:
        lifts = [
            f"{e['crps'][str(h)]['lift_pct']}% ({e['crps'][str(h)]['ci_pct'][0]}, {e['crps'][str(h)]['ci_pct'][1]})"
            for h in g["horizons"]
        ]
        lead = e["regime_lead"]
        lead_txt = f"{lead['incremental_vol_rank_corr']} ({lead['ci'][0]}, {lead['ci'][1]})" if "ci" in lead else "n/a"
        lines.append(
            f"| `{e['name']}` | **{e['verdict']}** | " + " | ".join(lifts) + f" | {lead_txt} | {e['reason']} |"
        )
    lines += ["", g["note"], ""]
    return "\n".join(lines)


def feedback_for_agent(report: dict[str, Any]) -> dict[str, Any]:
    """Reduce a gate report to the compact part the discovery agent sees in its next round."""
    g = report["gate"]
    return {
        "gate_window": g["window"],
        "discovery_cutoff": g["discovery_cutoff"],
        "signals": [
            {
                "name": e["name"],
                "verdict": e["verdict"],
                "reason": e["reason"],
                "crps_lift_pct": {h: c["lift_pct"] for h, c in e["crps"].items()},
                "vol_lead_rank_corr": e["regime_lead"].get("incremental_vol_rank_corr"),
            }
            for e in report["signals"]
        ],
    }


def load_feedback(path: Path) -> dict[str, Any]:
    return feedback_for_agent(json.loads(Path(path).read_text(encoding="utf-8")))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Out-of-sample keep/drop/revise verdicts for discovered signals.")
    parser.add_argument("--specs", type=Path, required=True, help="discovery-run record or spec-set JSON")
    parser.add_argument("--window-start", type=date.fromisoformat, default=None)
    parser.add_argument("--window-end", type=date.fromisoformat, default=DEFAULT_WINDOW_END)
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 21])
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--model", choices=["location_scale", "lightgbm"], default="location_scale")
    parser.add_argument("--base-covariates", nargs="*", default=list(DEFAULT_BASE_COVARIATES))
    parser.add_argument("--h41-rag-dir", type=Path, default=None, help="alternative data/h41_rag folder")
    parser.add_argument("--out-dir", type=Path, default=None, help="default: next to --specs")
    args = parser.parse_args(argv)
    cfg = GateConfig(
        window_start=args.window_start,
        window_end=args.window_end,
        horizons=tuple(args.horizons),
        stride=args.stride,
        model=args.model,
        base_covariates=tuple(args.base_covariates),
        h41_rag_dir=args.h41_rag_dir,
    )
    print(f"Gate config: {json.dumps(asdict(cfg), default=str)}", flush=True)
    report = run_gate(args.specs, cfg, out_dir=args.out_dir)
    print(render_markdown(report))
    print(f"Report: {report['gate']['report_file']}")


if __name__ == "__main__":
    main()
