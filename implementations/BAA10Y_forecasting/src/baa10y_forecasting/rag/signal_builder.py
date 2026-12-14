"""Turn a signal spec into a weekly series, deterministically and point-in-time.

``SignalBuilder.build(spec)`` gives one value per H.4.1 filing:

* ``table_line``      -- the line's value from the table store (``missing_as_zero``
  fills weeks where the line is not printed, e.g. before a facility existed);
* ``text_similarity`` -- the E5 cosine similarity between the query and that
  filing's own narrative chunks (best chunk, or mean of the best three);
* ``keyword_count``   -- how many of that filing's chunks mention any keyword.

Each raw value uses only its own filing, and every transform (``diff``,
``zscore_52w``, ...) looks only backwards, so the value for week *t* never
depends on anything published after *t*. ``build(spec, as_of=...)`` therefore
returns exactly the leading part of the full series.

``diagnose(spec, cutoff)`` is the quick in-sample check the agent sees: how the
signal lines up with *later* BAA10Y moves, using only weeks whose forward window
ends by the cut-off. It is a screening aid, not the validation gate.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from baa10y_forecasting.rag.hybrid_retriever import normalize_date_bound
from baa10y_forecasting.rag.paths import fred_cache_dir
from baa10y_forecasting.rag.signal_specs import (
    KeywordCountSource,
    SignalSpec,
    TableLineSource,
    TextSimilaritySource,
)
from baa10y_forecasting.rag.table_store import H41_RELEASE_TIME, TableStore


SERIES_COLUMNS = ["timestamp", "release_date", "available_at", "value"]
DIAGNOSTIC_HORIZONS = (5, 21)  # business days, matching the forecasting horizons


class SignalBuilder:
    """Build signal series from the table store and the vector index (both loaded lazily)."""

    def __init__(self, store: TableStore | None = None, index: Any | None = None, target: pd.Series | None = None):
        self._store = store
        self._index = index
        self._target = target
        self._text: dict[str, Any] | None = None

    # -- inputs -------------------------------------------------------------

    @property
    def store(self) -> TableStore:
        if self._store is None:
            self._store = TableStore()
        return self._store

    @property
    def index(self) -> Any:
        if self._index is None:
            from baa10y_forecasting.rag.corpus_index import CorpusIndex  # noqa: PLC0415 -- loads chromadb
            from baa10y_forecasting.rag.paths import vector_index_dir  # noqa: PLC0415

            self._index = CorpusIndex(vector_index_dir())
        return self._index

    def target(self) -> pd.Series:
        """BAA10Y spread level in percent, indexed by business day."""
        if self._target is None:
            frame = pd.read_parquet(fred_cache_dir() / "BAA10Y.parquet")
            self._target = (
                frame.assign(timestamp=pd.to_datetime(frame["timestamp"]))
                .set_index("timestamp")["value"]
                .astype(float)
                .dropna()
                .sort_index()
            )
        return self._target

    def _text_tables(self) -> dict[str, Any]:
        """H.4.1 narrative chunks with their filings (and vectors, loaded on first similarity query)."""
        if self._text is None:
            chunks = self.index.load_chunks()
            chunks = chunks[chunks["doc_family"] == "h41"][["chunk_id", "text"]].reset_index(drop=True)
            occ = self.index.load_occurrences()
            occ = occ[occ["chunk_id"].isin(set(chunks["chunk_id"]))][["chunk_id", "source_file"]]
            row_of = pd.Series(np.arange(len(chunks)), index=chunks["chunk_id"])
            occ = occ.assign(row=row_of.loc[occ["chunk_id"]].to_numpy())
            self._text = {"chunks": chunks, "occ": occ, "vectors": None}
        return self._text

    # -- raw weekly values ----------------------------------------------------

    def raw_series(self, source: Any, as_of: Any = None) -> pd.DataFrame:
        if isinstance(source, TableLineSource):
            frame = self._table_line(source, as_of)
        elif isinstance(source, TextSimilaritySource):
            frame = self._per_filing(self._similarity_by_filing(source), as_of)
        elif isinstance(source, KeywordCountSource):
            frame = self._per_filing(self._keyword_count_by_filing(source), as_of)
        else:
            raise TypeError(f"Unknown signal source {type(source).__name__}")
        return frame[SERIES_COLUMNS].sort_values("timestamp").reset_index(drop=True)

    def _table_line(self, source: TableLineSource, as_of: Any) -> pd.DataFrame:
        frame = self.store.series(
            source.labels,
            path=source.path or None,
            table_key=source.table_key,
            table_title=source.table_title or None,
            column=source.column or None,
            as_of=as_of,
        )
        if not source.missing_as_zero:
            return frame
        calendar = self._calendar(as_of)
        # Filings that could not be read at all (n_lines == 0) are not in the calendar, so they stay missing.
        merged = calendar.merge(frame[["release_date", "value"]], on="release_date", how="left")
        merged["value"] = merged["value"].fillna(0.0)
        return merged

    def _calendar(self, as_of: Any) -> pd.DataFrame:
        """Every filing with parsed tables, visible at ``as_of``."""
        filings = self.store.filings()
        filings = filings[filings["n_lines"] > 0][["release_date"]].drop_duplicates()
        return self._dated(filings.assign(release_date=pd.to_datetime(filings["release_date"])), as_of)

    @staticmethod
    def _dated(frame: pd.DataFrame, as_of: Any) -> pd.DataFrame:
        out = frame.copy()
        out["timestamp"] = out["release_date"] - pd.Timedelta(days=1)
        out["available_at"] = out["release_date"].dt.strftime("%Y%m%d").add(H41_RELEASE_TIME).astype("int64")
        bound = normalize_date_bound(as_of, is_upper=True)
        if bound is not None:
            out = out[out["available_at"] <= bound]
        return out.sort_values("release_date").reset_index(drop=True)

    def _per_filing(self, values: pd.Series, as_of: Any) -> pd.DataFrame:
        """``values`` is indexed by source file ``h41_YYYYMMDD.pdf``."""
        release = pd.to_datetime(values.index.str.extract(r"h41_(\d{8})")[0], format="%Y%m%d")
        frame = pd.DataFrame({"release_date": release.to_numpy(), "value": values.to_numpy()})
        return self._dated(frame.dropna(subset=["release_date"]), as_of)

    def _similarity_by_filing(self, source: TextSimilaritySource) -> pd.Series:
        text = self._text_tables()
        if text["vectors"] is None:
            text["vectors"] = self.index.get_embeddings(text["chunks"]["chunk_id"].tolist())
        sims = text["vectors"] @ np.asarray(self.index.embedder.embed_query(source.query), dtype=np.float32)
        occ = text["occ"].assign(sim=sims[text["occ"]["row"].to_numpy()])
        grouped = occ.groupby("source_file")["sim"]
        if source.aggregation == "max":
            return grouped.max()
        return grouped.apply(lambda s: float(np.sort(s.to_numpy())[-3:].mean()))

    def _keyword_count_by_filing(self, source: KeywordCountSource) -> pd.Series:
        text = self._text_tables()
        lower = text["chunks"]["text"].str.lower()
        hit = np.zeros(len(lower), dtype=bool)
        for kw in source.keywords:
            hit |= lower.str.contains(kw.lower(), regex=False).to_numpy()
        occ = text["occ"].assign(hit=hit[text["occ"]["row"].to_numpy()])
        return occ.groupby("source_file")["hit"].sum().astype(float)

    # -- transform ------------------------------------------------------------

    def build(self, spec: SignalSpec, as_of: Any = None) -> pd.DataFrame:
        """Return ``timestamp, release_date, available_at, value`` with the spec's transform applied."""
        frame = self.raw_series(spec.source, as_of=as_of)
        frame["value"] = apply_transform(frame["value"], spec.transform)
        return frame.dropna(subset=["value"]).reset_index(drop=True)

    # -- screening diagnostics ---------------------------------------------------

    def diagnose(self, spec: SignalSpec, cutoff: Any) -> dict[str, Any]:
        """Summarize the signal up to ``cutoff`` and how it lines up with later BAA10Y moves."""
        frame = self.build(spec, as_of=cutoff)
        if frame.empty:
            return {"name": spec.name, "n_weeks": 0, "problem": "no values before the cut-off"}
        cutoff_day = pd.Timestamp(str(normalize_date_bound(cutoff, is_upper=True))[:8])
        out: dict[str, Any] = {
            "name": spec.name,
            "n_weeks": len(frame),
            "first_week": str(frame["timestamp"].iloc[0].date()),
            "last_week": str(frame["timestamp"].iloc[-1].date()),
            "share_nonzero": round(float((frame["value"] != 0).mean()), 3),
            "latest_value": round(float(frame["value"].iloc[-1]), 4),
            "quantiles": {q: round(float(frame["value"].quantile(q)), 4) for q in (0.05, 0.5, 0.95)},
        }
        joined = _with_forward_moves(frame, self.target(), cutoff_day)
        for h in DIAGNOSTIC_HORIZONS:
            sub = joined.dropna(subset=[f"fwd_{h}"])
            if len(sub) < 26 or sub["value"].nunique() < 3:
                out[f"h{h}"] = {"n": len(sub), "note": "too few usable weeks or a near-constant signal"}
                continue
            signed = float(sub["value"].corr(sub[f"fwd_{h}"], method="spearman")) * spec.expected_sign
            out[f"h{h}"] = {
                "n": len(sub),
                "rank_corr_with_change_x_expected_sign": round(signed, 3),
                "rank_corr_with_abs_change": round(
                    float(sub["value"].corr(sub[f"fwd_{h}"].abs(), method="spearman")), 3
                ),
                "approx_independent_obs": len(sub) * 5 // max(h, 5),
            }
        out["note"] = (
            "In-sample screening only. Forward windows overlap, so nearby weeks are not independent; "
            "rank correlations of about 0.1 or less are indistinguishable from noise. A positive "
            "'x_expected_sign' value means the signal moved the way the hypothesis says."
        )
        return out


def apply_transform(values: pd.Series, transform: str) -> pd.Series:
    """Backward-looking transforms only: the value at week t uses weeks up to t."""
    x = values.astype(float).reset_index(drop=True)
    if transform == "level":
        return x
    if transform == "diff":
        return x.diff()
    if transform == "pct_change":
        prev = x.shift(1)
        return ((x - prev) / prev.abs()).replace([np.inf, -np.inf], np.nan)
    if transform == "log_level":
        return np.sign(x) * np.log1p(x.abs())
    if transform == "zscore_52w":
        mean = x.rolling(52, min_periods=26).mean()
        std = x.rolling(52, min_periods=26).std()
        return ((x - mean) / std.replace(0.0, np.nan)).clip(-10, 10)
    if transform == "active_indicator":
        return (x.abs() > 0).astype(float)
    raise ValueError(f"Unknown transform {transform!r}")


def _with_forward_moves(frame: pd.DataFrame, spread: pd.Series, cutoff_day: pd.Timestamp) -> pd.DataFrame:
    """Attach the BAA10Y change (bp) over the h business days after each signal becomes usable.

    A filing published on Thursday is usable from the next business day
    (``data.py``'s one-business-day lag); only windows ending by the cut-off count.
    """
    days = spread.index
    out = frame[["timestamp", "release_date", "value"]].copy()
    usable = out["release_date"] + pd.offsets.BDay(1)
    pos = days.searchsorted(usable.to_numpy())
    for h in DIAGNOSTIC_HORIZONS:
        fwd = np.full(len(out), np.nan)
        for i, p in enumerate(pos):
            if p + h < len(days) and days[p + h] <= cutoff_day:
                fwd[i] = (spread.iloc[p + h] - spread.iloc[p]) * 100.0
        out[f"fwd_{h}"] = fwd
    return out
