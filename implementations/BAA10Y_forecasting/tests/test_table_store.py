"""Tests for H.4.1 table-line parsing and the table store.

Synthetic pages reproduce layouts seen in real filings (2000, 2008, 2025), so the
tests run without the PDFs. Run from ``tests/`` (see RAGtools/running_the_pipeline.md).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from baa10y_forecasting.rag.table_extraction import RawLine, parse_page_lines, split_label_values  # noqa: E402
from baa10y_forecasting.rag.table_store import AmbiguousLineError, TableStore, lines_frame  # noqa: E402


def _page(*lines: tuple[float, str]) -> list[RawLine]:
    return [RawLine(text, x0) for x0, text in lines]


TABLE_1_2008 = _page(
    (35, "1. Factors Affecting Reserve Balances of Depository Institutions"),
    (35, "Millions of dollars"),
    (35, "Reserve Bank credit, related items, and Averages of daily figures"),
    (35, "at Federal Reserve Banks Oct 29, 2008 Oct 22, 2008 Oct 31, 2007 Oct 29, 2008"),
    (35, "Reserve Bank credit 1,872,948 + 69,648 +1,010,315 1,953,486"),
    (44, "Other loans 388,809 - 29,771 + 388,526 369,763"),
    (53, "Primary credit 111,946 + 6,192 + 111,756 110,737"),
    (53, "Asset-backed commercial paper money"),
    (53, "market mutual fund liquidity facility 99,902 - 14,317 + 99,902 96,010"),
    (44, "Net portfolio holdings of Commercial Paper"),
    (53, "Funding Facility LLC6 40,819 + 40,819 + 40,819 144,808"),
    (44, "Float -1,240 - 192 - 510 -1,234"),
    (35, "Currency in circulation8 857,448 + 2,931 + 44,366 860 ,588"),
    (35, "Note: Components may not sum to totals because of rounding."),
    (36, "6. Refer to table 4 and the notes on consolidation 2,000"),
)


def test_rows_keep_every_column_and_rejoin_wrapped_labels() -> None:
    rows = {r.label: r for r in parse_page_lines([TABLE_1_2008])}
    # Header and footnote lines that end in numbers are not rows.
    assert set(rows) == {
        "Reserve Bank credit",
        "Other loans",
        "Primary credit",
        "Asset-backed commercial paper money market mutual fund liquidity facility",
        "Net portfolio holdings of Commercial Paper Funding Facility LLC",
        "Float",
        "Currency in circulation",
    }
    cpff = rows["Net portfolio holdings of Commercial Paper Funding Facility LLC"]
    assert cpff.table_key == "factors_affecting_reserves" and cpff.table_number == "1"
    assert dict(zip(cpff.columns, cpff.values, strict=True)) == {
        "week_avg": 40819,
        "chg_prev_week": 40819,
        "chg_year_ago": 40819,
        "wednesday": 144808,
    }
    assert rows["Float"].values == [-1240, -192, -510, -1234]
    assert rows["Currency in circulation"].values[-1] == 860588  # "860 ,588" as printed
    assert rows["Primary credit"].path == "Reserve Bank credit > Other loans > Primary credit"


def test_per_bank_rows_need_thirteen_columns_that_add_up() -> None:
    page = _page(
        (14, "6. Statement of Condition of Each Federal Reserve Bank, September 10, 2025"),
        (14, "Millions of dollars"),
        (23, "Coin 1,478 49 56 181 46 203 113 242 34 59 97 156 243"),
        # Signs printed after the number, as in the 2025 interdistrict line.
        (
            23,
            "Interdistrict settlement account 0- 140- 163,788+ 188+ 7,015- 40,655+ 34,107+ 67,943+ 7,154+ "
            "11,094+ 15,791+ 21,647 + 39,645",
        ),
        # Pre-2009 layout: digits split by stray spaces cannot be recovered.
        (23, "Gold certificate account 11,04 8 53 5 4,43 0 41 4 52 0 75 0 80 2 1,06 4 35 9 15 8 34 0 51 4 1,162"),
    )
    rows = {r.label: r for r in parse_page_lines([page])}
    assert rows["Coin"].parse_ok and rows["Coin"].values[:2] == [1478, 49]
    inter = rows["Interdistrict settlement account"]
    assert inter.parse_ok and inter.values[:3] == [0, -140, -163788] and inter.columns[2] == "new_york"
    gold = rows["Gold certificate account"]
    assert not gold.parse_ok and gold.values == []  # kept for discovery, but no numbers


def test_2000_layout_totals_and_not_applicable_markers() -> None:
    page = _page(
        (36, "Consolidated Statement of Condition of all Federal Reserve Banks"),
        (36, "Millions of dollars"),
        (36, "Coin 531 + 34 + 116"),
        (36, "U.S. government securities (2)"),
        (50, "Bought outright—Bills 201,252 + 3,510 + 2,534"),
        (115, "Notes (3) 221,017 + 318 + 23,897"),
        (65, "Total bought outright (5) 508,029 + 3,890 + 37,523"),
        (36, "Other assets (6) 33,751 + 215 + 1,383"),
        (67, "TOTAL ASSETS (962) 593,152 + 8,763 + 51,307"),
    )
    rows = {r.label: r for r in parse_page_lines([page])}
    # A total nests only under a heading, never under the data row printed above it.
    assert rows["Total bought outright"].path == "U.S. government securities > Total bought outright"
    assert rows["TOTAL ASSETS"].path == "TOTAL ASSETS"
    assert rows["Bought outright-Bills"].values == [201252, 3510, 2534]

    label, tokens = split_label_values("Over 10 years ——— 68,132 + 2 0 0 ———")
    assert label == "Over 10 years" and tokens == ["...", "68,132", "+2", "0", "0", "..."]


def _store(tmp_path: Path) -> TableStore:
    def filing(name: str, release: str, reserves: str, foreign_label: str) -> pd.DataFrame:
        page = _page(
            (35, "1. Factors Affecting Reserve Balances of Depository Institutions"),
            (35, "Millions of dollars"),
            (35, "Repurchase agreements 17 + 17 0 12"),
            (44, "Foreign official 0 0 - 1 0"),
            (44, "Others 16 + 16 + 1 12"),
            (35, "Deposits with F.R. Banks, other than reserve balances 899,299 + 67,854 - 22,084 898,227"),
            (44, f"{foreign_label} 9,436 + 1 - 299 9,441"),
            (44, "U.S. Treasury, General Account 672,274 + 74,761 - 83,684 667,585"),
            (35, f"{reserves} 3,160,774 - 20,927 - 160,044 3,150,913"),
        )
        return lines_frame(parse_page_lines([page]), name, release)

    lines = pd.concat(
        [
            filing("h41_20000420.pdf", "2000-04-20", "Reserve balances with F.R. Banks (6)", "Foreign official"),
            filing("h41_20250911.pdf", "2025-09-11", "Reserve balances with Federal Reserve Banks", "Foreign official"),
        ],
        ignore_index=True,
    )
    store_dir = tmp_path / "store"
    store_dir.mkdir()
    lines.to_parquet(store_dir / "table_lines.parquet", index=False)
    return TableStore(store_dir)


def test_series_is_leak_safe_and_accepts_label_aliases(tmp_path: Path) -> None:
    store = _store(tmp_path)
    aliases = ["Reserve balances with Federal Reserve Banks", "Reserve balances with F.R. Banks"]
    full = store.series(aliases)
    assert list(full["timestamp"].dt.strftime("%Y-%m-%d")) == ["2000-04-19", "2025-09-10"]
    assert list(store.series(aliases, column="wednesday")["value"]) == [3150913, 3150913]

    # The 2025 filing is published at 4:30 p.m. on Sep 11: invisible before then.
    assert len(store.series(aliases, as_of="202509111629")) == 1
    assert len(store.series(aliases, as_of="202509111630")) == 2
    assert store.catalog(as_of="2000-12-31")["first_release"].max() == pd.Timestamp("2000-04-20")


def test_ambiguous_label_must_be_resolved_by_path(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(AmbiguousLineError, match="Pass path="):
        store.series("Foreign official")
    deposits = store.series(path="Deposits with F.R. Banks, other than reserve balances > Foreign official")
    assert list(deposits["value"]) == [9436, 9436]
    assert len(store.find_lines("foreign official deposits")) == 1
