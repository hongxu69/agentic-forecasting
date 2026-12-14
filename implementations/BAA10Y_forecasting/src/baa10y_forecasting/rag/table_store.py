"""Table store: every H.4.1 table line, by week, with numbers kept as numbers.

Built by ``build_table_store.py`` into ``data/h41_rag/table_store/``:

* ``table_lines.parquet`` -- one row per printed table line per filing
  (:class:`~baa10y_forecasting.rag.table_extraction.TableLine` plus the filing's
  dates).
* ``filings.parquet`` -- one row per filing: how many lines parsed, and the error
  if the PDF could not be read.

Dates, matching the rest of the pipeline:

* ``release_date`` -- the Thursday the filing was published (from its file name);
* ``timestamp`` -- the Wednesday the figures describe (``release_date - 1 day``),
  the same convention as ``build_structured_series.py``;
* ``available_at`` -- ``YYYYMMDDHHMM`` of publication (4:30 p.m. Eastern), the
  same convention as the vector index. Every lookup takes ``as_of`` and only sees
  filings with ``available_at <= as_of``, so a backtest cannot read a number
  before it was published.

Typical use by an agent: ``catalog()`` or ``find_lines()`` to discover which
lines exist (and since when), then ``series()`` to pull one as a weekly series.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from baa10y_forecasting.rag.hybrid_retriever import normalize_date_bound
from baa10y_forecasting.rag.paths import table_store_dir
from baa10y_forecasting.rag.table_extraction import TABLE_NAMES, normalize_label, primary_column


LINES_FILE = "table_lines.parquet"
FILINGS_FILE = "filings.parquet"
H41_RELEASE_TIME = "1630"  # 4:30 p.m. Eastern, the H.4.1 publication time


class AmbiguousLineError(ValueError):
    """A label matched more than one line in the same filing; pass ``path`` (or ``table_title``) to choose."""


class TableStore:
    def __init__(self, store_dir: Path | None = None) -> None:
        self.store_dir = Path(store_dir) if store_dir else table_store_dir()
        self._lines: pd.DataFrame | None = None

    # -- loading ------------------------------------------------------------

    @property
    def lines_path(self) -> Path:
        return self.store_dir / LINES_FILE

    @property
    def filings_path(self) -> Path:
        return self.store_dir / FILINGS_FILE

    def exists(self) -> bool:
        return self.lines_path.exists()

    @property
    def lines(self) -> pd.DataFrame:
        if self._lines is None:
            if not self.exists():
                raise FileNotFoundError(
                    f"No table store at {self.store_dir}; run src/baa10y_forecasting/rag/build_table_store.py first."
                )
            self._lines = pd.read_parquet(self.lines_path)
        return self._lines

    def filings(self) -> pd.DataFrame:
        return pd.read_parquet(self.filings_path)

    def _visible(self, as_of: Any = None, parsed_only: bool = True) -> pd.DataFrame:
        df = self.lines
        bound = normalize_date_bound(as_of, is_upper=True)
        if bound is not None:
            df = df[df["available_at"] <= bound]
        if parsed_only:
            df = df[df["parse_ok"]]
        return df

    # -- discovery ----------------------------------------------------------

    def catalog(self, as_of: Any = None, table_key: str | None = None) -> pd.DataFrame:
        """One row per distinct line (``table_key`` + normalized path) visible at ``as_of``.

        Columns: table_key, path, label, first_release, last_release, n_filings,
        last_value (primary column, as of the last visible filing), columns.
        Includes lines whose values could not be parsed (``n_parsed`` tells how
        many filings had usable numbers), so discovery is not limited by parsing.
        """
        df = self._visible(as_of, parsed_only=False)
        if table_key:
            df = df[df["table_key"] == table_key]
        if df.empty:
            return pd.DataFrame(
                columns=[
                    "table_key",
                    "path",
                    "label",
                    "first_release",
                    "last_release",
                    "n_filings",
                    "n_parsed",
                    "last_value",
                    "columns",
                ]
            )
        df = df.sort_values("release_date")
        grouped = df.groupby(["table_key", "path_norm"], sort=False)
        out = grouped.agg(
            path=("path", "last"),
            label=("label", "last"),
            first_release=("release_date", "min"),
            last_release=("release_date", "max"),
            n_filings=("source_file", "nunique"),
            n_parsed=("parse_ok", "sum"),
        )
        last_ok = df[df["parse_ok"]].groupby(["table_key", "path_norm"], sort=False).tail(1)
        last_ok = last_ok.set_index(["table_key", "path_norm"])
        out = out.join(last_ok[["value", "columns"]].rename(columns={"value": "last_value"}))
        return out.reset_index().drop(columns="path_norm").sort_values(["table_key", "first_release", "path"])

    def find_lines(self, text: str, as_of: Any = None, table_key: str | None = None, limit: int = 20) -> pd.DataFrame:
        """Catalog lines whose path contains every word of ``text`` (case- and punctuation-insensitive).

        For meaning-based discovery ("which lines measure emergency lending?") use
        the hybrid retriever with ``doc_families=["h41_table"]``: line labels are
        indexed there too.
        """
        words = [w for w in normalize_label(text).split() if w]
        cat = self.catalog(as_of=as_of, table_key=table_key)
        if not words or cat.empty:
            return cat.head(0)
        norm = cat["path"].map(normalize_label)
        mask = pd.Series(True, index=cat.index)
        for w in words:
            mask &= norm.str.contains(re.escape(w), regex=True)
        return cat[mask].sort_values("n_filings", ascending=False).head(limit)

    # -- values ------------------------------------------------------------

    def series(
        self,
        label: str | Sequence[str] | None = None,
        *,
        path: str | Sequence[str] | None = None,
        table_key: str = "factors_affecting_reserves",
        table_title: str | None = None,
        column: str | None = None,
        as_of: Any = None,
    ) -> pd.DataFrame:
        """Return a weekly series for one table line, as published up to ``as_of``.

        ``label`` matches the row label and ``path`` the full ``Parent > Child``
        path, both after normalization; each may be a list of aliases, because
        labels change across eras ("Securities held outright" was "Bought
        outright-system account" in 2000). ``table_title`` filters by a fragment
        of the table title (needed for ``facility_llc``, where each facility has
        its own table). ``column`` defaults to the table's primary column.

        Returns columns ``timestamp`` (statement Wednesday), ``release_date``,
        ``available_at``, ``value``, ``path``. Filings where the line is absent
        are simply missing (not zero). Raises :class:`AmbiguousLineError` if a
        filing has more than one matching line.
        """
        if label is None and path is None:
            raise ValueError("Pass label or path.")
        df = self._visible(as_of)
        df = df[df["table_key"] == table_key]
        if table_title:
            df = df[df["table_title"].str.lower().str.contains(table_title.lower(), regex=False)]
        if label is not None:
            df = df[df["label_norm"].isin(_aliases(label))]
        if path is not None:
            df = df[df["path_norm"].isin(_aliases(path))]

        dupes = df.groupby("source_file")["path_norm"].nunique()
        if (dupes > 1).any():
            first = dupes[dupes > 1].index[0]
            options = sorted(df.loc[df["source_file"] == first, "path"].unique())
            raise AmbiguousLineError(f"{len(options)} lines match in {first}: {options}. Pass path= to choose one.")
        df = df.drop_duplicates("source_file", keep="first")  # the same line repeated on a continuation page

        values = [_pick(cols, vals, column) for cols, vals in zip(df["columns"], df["values"], strict=True)]
        out = pd.DataFrame(
            {
                "timestamp": df["timestamp"].to_numpy(),
                "release_date": df["release_date"].to_numpy(),
                "available_at": df["available_at"].to_numpy(),
                "value": values,
                "path": df["path"].to_numpy(),
            }
        )
        return out.dropna(subset=["value"]).sort_values("timestamp").reset_index(drop=True)

    def snapshot(self, release_date: Any, table_key: str | None = None) -> pd.DataFrame:
        """All parsed lines of one filing (``release_date`` as ``YYYY-MM-DD`` or a date)."""
        day = pd.Timestamp(release_date).normalize()
        df = self.lines[self.lines["release_date"] == day]
        if table_key:
            df = df[df["table_key"] == table_key]
        return df.sort_values(["page", "line_no"]).reset_index(drop=True)


def _aliases(value: str | Sequence[str]) -> set[str]:
    items = [value] if isinstance(value, str) else list(value)
    return {_normalize_path(v) for v in items}


def _normalize_path(path: str) -> str:
    return " > ".join(normalize_label(part) for part in path.split(">"))


def _pick(columns: Sequence[str], values: Sequence[float | None], column: str | None) -> float | None:
    cols = list(columns)
    name = column or primary_column(cols)
    if name is None or name not in cols:
        return None
    return values[cols.index(name)]


def lines_frame(rows: Sequence[Any], source_file: str, release_date: str) -> pd.DataFrame:
    """Turn one filing's :class:`TableLine` rows into the stored frame (adds dates and the normalized path)."""
    release = pd.Timestamp(release_date)
    df = pd.DataFrame([r.__dict__ for r in rows])
    if df.empty:
        return df
    df.insert(0, "source_file", source_file)
    df.insert(1, "release_date", release)
    df.insert(2, "timestamp", release - pd.Timedelta(days=1))
    df.insert(3, "available_at", int(release.strftime("%Y%m%d") + H41_RELEASE_TIME))
    df["path_norm"] = df["path"].map(_normalize_path)
    df["value"] = [_pick(c, v, None) for c, v in zip(df["columns"], df["values"], strict=True)]
    return df


def describe_line(table_key: str, path: str) -> str:
    """Text indexed in the vector DB for one table line, so the retriever can discover it."""
    return f"H.4.1 table line: {TABLE_NAMES.get(table_key, table_key)} > {path}"
