"""Build or update the table store: every numeric line of every H.4.1 table, by week.

Writes ``data/h41_rag/table_store/table_lines.parquet`` and ``filings.parquet``
(see ``table_store.py``). Re-running is incremental: only filings not yet in the
store are parsed. ``--rebuild`` starts again from nothing.

After the build it cross-checks two lines against the Phase A series
(``ReserveBalancesLevel.parquet``, ``SecuritiesHeldOutrightLevel.parquet``), when
those exist, and reports how many weeks agree.

Usage (nested venv, see ``RAGtools/running_the_pipeline.md``)::

    .venv/Scripts/python.exe src/baa10y_forecasting/rag/build_table_store.py [--rebuild] [--limit N] [--workers N]
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402

from baa10y_forecasting.rag.paths import h41_pdfs_dir, h41_rag_output_dir, table_store_dir  # noqa: E402
from baa10y_forecasting.rag.table_extraction import parse_filing_tables  # noqa: E402
from baa10y_forecasting.rag.table_store import TableStore, lines_frame  # noqa: E402


_FILENAME_DATE = re.compile(r"h41_(\d{4})(\d{2})(\d{2})")


def _parse_one(pdf_path: str) -> tuple[str, str, pd.DataFrame, str | None]:
    name = Path(pdf_path).name
    m = _FILENAME_DATE.search(name)
    if not m:
        return name, "", pd.DataFrame(), "file name does not match h41_YYYYMMDD.pdf"
    release = "-".join(m.groups())
    try:
        return name, release, lines_frame(parse_filing_tables(Path(pdf_path)), name, release), None
    except Exception as exc:  # noqa: BLE001 -- one unreadable filing must not stop the build
        return name, release, pd.DataFrame(), f"{type(exc).__name__}: {exc}"


def _cross_check(store: TableStore) -> None:
    """Compare the store with the Phase A regex series, which read the same Table 1 lines."""
    checks = {
        "ReserveBalancesLevel.parquet": [
            "reserve balances with federal reserve banks",
            "reserve balances with f.r. banks",
        ],
        "SecuritiesHeldOutrightLevel.parquet": ["securities held outright", "bought outright-system account"],
    }
    for file_name, aliases in checks.items():
        ref_path = h41_rag_output_dir() / file_name
        if not ref_path.exists():
            continue
        ref = pd.read_parquet(ref_path)
        ours = store.series(aliases, column="week_avg")
        merged = ref.merge(ours[["timestamp", "value"]], on="timestamp", how="outer", suffixes=("_phase_a", "_store"))
        both = merged.dropna()
        agree = (both["value_phase_a"] - both["value_store"]).abs() < 0.5
        print(
            f"  {file_name}: {len(ref)} weeks in Phase A, {len(ours)} in the store; "
            f"{agree.sum()}/{len(both)} shared weeks agree"
            + (f"; e.g. disagreement at {both.loc[~agree, 'timestamp'].iloc[0].date()}" if (~agree).any() else "")
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rebuild", action="store_true", help="discard the existing store first")
    parser.add_argument("--limit", type=int, default=None, help="parse only the first N filings (smoke run)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--store-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    store_dir = args.store_dir or table_store_dir()
    store_dir.mkdir(parents=True, exist_ok=True)
    store = TableStore(store_dir)
    old_lines = pd.DataFrame()
    old_filings = pd.DataFrame()
    if store.exists() and not args.rebuild:
        old_lines, old_filings = pd.read_parquet(store.lines_path), pd.read_parquet(store.filings_path)

    pdfs = sorted(h41_pdfs_dir().glob("h41_*.pdf"))
    if args.limit:
        pdfs = pdfs[: args.limit]
    done = set(old_filings["source_file"]) if len(old_filings) else set()
    todo = [p for p in pdfs if p.name not in done]
    print(f"{len(pdfs)} filings; {len(done)} already in the store; parsing {len(todo)} with {args.workers} workers")

    start = time.time()
    frames: list[pd.DataFrame] = []
    filing_rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_parse_one, str(p)) for p in todo]
        for n, fut in enumerate(as_completed(futures), start=1):
            name, release, frame, error = fut.result()
            frames.append(frame)
            filing_rows.append(
                {
                    "source_file": name,
                    "release_date": pd.Timestamp(release) if release else pd.NaT,
                    "n_lines": len(frame),
                    "n_parsed": int(frame["parse_ok"].sum()) if len(frame) else 0,
                    "error": error,
                }
            )
            if n % 100 == 0:
                print(f"  {n}/{len(todo)} parsed ({time.time() - start:.0f}s)")

    lines = pd.concat([old_lines, *[f for f in frames if len(f)]], ignore_index=True)
    filings = pd.concat([old_filings, pd.DataFrame(filing_rows)], ignore_index=True)
    lines = lines.sort_values(["release_date", "page", "line_no"]).reset_index(drop=True)
    filings = filings.sort_values("source_file").reset_index(drop=True)
    lines.to_parquet(store.lines_path, index=False)
    filings.to_parquet(store.filings_path, index=False)

    empty = filings[filings["n_lines"] == 0]
    print(
        f"Done in {time.time() - start:.0f}s: {len(lines)} table lines from {len(filings)} filings "
        f"({lines['parse_ok'].mean():.1%} with usable numbers); {len(empty)} filings gave no lines."
    )
    if len(empty):
        print("  e.g. " + ", ".join(f"{r.source_file} ({r.error or 'no text'})" for r in empty.head(5).itertuples()))
    print(lines.groupby("table_key")["parse_ok"].agg(lines="size", usable="sum").to_string())
    print("Cross-check against Phase A:")
    _cross_check(TableStore(store_dir))


if __name__ == "__main__":
    main()
