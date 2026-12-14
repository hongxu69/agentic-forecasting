"""Tests for signal specs and the deterministic signal builder (run from ``tests/`` in the nested venv)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from baa10y_forecasting.rag.signal_builder import SignalBuilder, apply_transform  # noqa: E402
from baa10y_forecasting.rag.signal_specs import SignalSpec, SignalSpecSet  # noqa: E402
from baa10y_forecasting.rag.table_extraction import RawLine, parse_page_lines  # noqa: E402
from baa10y_forecasting.rag.table_store import TableStore, lines_frame  # noqa: E402


EVIDENCE = [{"source_file": "h41_20081030.pdf", "file_date": 200810301630, "excerpt": "CPFF LLC"}]


def _spec(**overrides: object) -> SignalSpec:
    base = {
        "name": "cpff_holdings",
        "description": "CPFF net portfolio holdings",
        "hypothesis": "Fed purchases of commercial paper signal a frozen funding market.",
        "regime_link": "funding_stress",
        "expected_sign": 1,
        "source": {"kind": "table_line", "table_key": "factors_affecting_reserves", "labels": ["CPFF holdings"]},
        "evidence": EVIDENCE,
    }
    return SignalSpec.model_validate({**base, **overrides})


@pytest.mark.parametrize("transform", ["diff", "pct_change", "zscore_52w", "log_level", "active_indicator"])
def test_transforms_only_look_backwards(transform: str) -> None:
    rng = np.random.default_rng(0)
    x = pd.Series(np.abs(rng.normal(100, 30, 120)))
    full = apply_transform(x, transform)
    prefix = apply_transform(x.iloc[:80], transform)
    pd.testing.assert_series_equal(full.iloc[:80], prefix)  # adding later weeks never changes earlier values


def test_spec_set_rejects_late_evidence_and_duplicate_names() -> None:
    late = _spec(evidence=[{"source_file": "h41_20200319.pdf", "file_date": 202003191630, "excerpt": "x"}])
    with pytest.raises(ValidationError, match="after the cut-off"):
        SignalSpecSet(cutoff="2010-12-31", specs=[late])
    with pytest.raises(ValidationError, match="unique"):
        SignalSpecSet(cutoff="2010-12-31", specs=[_spec(), _spec()])


def _store(tmp_path: Path) -> TableStore:
    def filing(release: str, cpff: str | None) -> pd.DataFrame:
        lines = [
            (35, "1. Factors Affecting Reserve Balances of Depository Institutions"),
            (35, "Millions of dollars"),
            (35, "Reserve Bank credit 900,000 + 1 + 1 900,000"),
        ]
        if cpff:
            lines.append((44, f"CPFF holdings {cpff} + 1 + 1 {cpff}"))
        rows = parse_page_lines([[RawLine(t, x) for x, t in lines]])
        return lines_frame(rows, f"h41_{release.replace('-', '')}.pdf", release)

    releases = [("2008-10-16", None), ("2008-10-23", None), ("2008-10-30", "40,819"), ("2008-11-06", "243,305")]
    store_dir = tmp_path / "store"
    store_dir.mkdir()
    pd.concat([filing(r, v) for r, v in releases], ignore_index=True).to_parquet(store_dir / "table_lines.parquet")
    pd.DataFrame(
        {
            "source_file": [f"h41_{r.replace('-', '')}.pdf" for r, _ in releases],
            "release_date": pd.to_datetime([r for r, _ in releases]),
            "n_lines": 2,
            "n_parsed": 2,
            "error": None,
        }
    ).to_parquet(store_dir / "filings.parquet")
    return TableStore(store_dir)


def test_facility_line_is_zero_before_it_exists_and_respects_as_of(tmp_path: Path) -> None:
    builder = SignalBuilder(store=_store(tmp_path))
    spec = _spec(
        source={
            "kind": "table_line",
            "table_key": "factors_affecting_reserves",
            "labels": ["CPFF holdings"],
            "missing_as_zero": True,
        }
    )
    full = builder.build(spec)
    assert list(full["value"]) == [0.0, 0.0, 40819.0, 243305.0]
    assert list(full["timestamp"].dt.strftime("%Y-%m-%d"))[0] == "2008-10-15"  # statement Wednesday
    # Published 4:30 p.m. on Nov 6: invisible one minute earlier.
    assert len(builder.build(spec, as_of="200811061629")) == 3


class _FakeIndex:
    """Three chunks; vectors are unit axes so cosine similarity is easy to read off."""

    def __init__(self) -> None:
        self.chunks = pd.DataFrame(
            {
                "chunk_id": ["a", "b", "c"],
                "doc_family": "h41",
                "text": ["Credit extended under section 13(3).", "Reserve balances rose.", "New liquidity facility."],
            }
        )
        self.occ = pd.DataFrame(
            {
                "chunk_id": ["b", "a", "b", "c"],
                "source_file": ["h41_20081016.pdf", "h41_20081030.pdf", "h41_20081030.pdf", "h41_20081106.pdf"],
            }
        )
        self.embedder = self

    def load_chunks(self) -> pd.DataFrame:
        return self.chunks

    def load_occurrences(self) -> pd.DataFrame:
        return self.occ

    def get_embeddings(self, ids: list[str]) -> np.ndarray:
        return np.eye(3, dtype=np.float32)[[["a", "b", "c"].index(i) for i in ids]]

    def embed_query(self, text: str) -> np.ndarray:  # noqa: ARG002
        return np.array([0.8, 0.0, 0.6], dtype=np.float32)


def test_text_sources_score_each_filing_on_its_own_chunks(tmp_path: Path) -> None:
    builder = SignalBuilder(store=_store(tmp_path), index=_FakeIndex())
    kw = builder.build(_spec(source={"kind": "keyword_count", "keywords": ["section 13(3)", "LIQUIDITY FACILITY"]}))
    assert dict(zip(kw["release_date"].dt.strftime("%m-%d"), kw["value"], strict=True)) == {
        "10-16": 0.0,
        "10-30": 1.0,
        "11-06": 1.0,
    }
    sim = builder.build(_spec(source={"kind": "text_similarity", "query": "emergency lending facilities"}))
    assert list(sim["value"].round(2)) == [0.0, 0.8, 0.6]  # max over that filing's chunks only
