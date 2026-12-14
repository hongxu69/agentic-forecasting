"""Repo-root-relative path resolution, mirroring ``data.py``'s ``_repo_root`` convention."""

from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    """Walk up from this file looking for the sibling ``aieng-forecasting`` dir.

    Same approach as ``BAA10Y_forecasting.data._repo_root`` -- kept independent
    (not imported from there) so this package has no dependency on ``data.py``.
    """
    here = Path(__file__).resolve()
    for p in (here, *here.parents):
        if (p / "aieng-forecasting").is_dir():
            return p
    raise RuntimeError("Could not locate repo root (no ancestor with an 'aieng-forecasting' dir).")


def h41_pdfs_dir() -> Path:
    return repo_root() / "h41_pdfs"


def h41_rag_output_dir() -> Path:
    out = repo_root() / "data" / "h41_rag"
    out.mkdir(parents=True, exist_ok=True)
    return out


def vector_index_dir() -> Path:
    """Return the retrieval-index directory (Chroma plus chunk and occurrence tables; gitignored)."""
    out = h41_rag_output_dir() / "vector_index"
    out.mkdir(parents=True, exist_ok=True)
    return out


def extra_documents_dir() -> Path:
    """Return the folder of non-H.4.1 documents (FOMC statements, reports) indexed with the filings."""
    return Path(__file__).resolve().parents[3] / "unstructured_data"


def table_store_dir() -> Path:
    """Return the table-store directory (every parsed H.4.1 table line; gitignored)."""
    out = h41_rag_output_dir() / "table_store"
    out.mkdir(parents=True, exist_ok=True)
    return out


def fred_cache_dir() -> Path:
    """Return the FRED cache (``data/fred/``), where ``BAA10Y.parquet`` lives."""
    return repo_root() / "data" / "fred"


def signals_dir() -> Path:
    """Return the folder of built discovered-signal series (``signal_<name>.parquet``; gitignored)."""
    out = h41_rag_output_dir() / "signals"
    out.mkdir(parents=True, exist_ok=True)
    return out


def signal_specs_dir() -> Path:
    """Return the folder where signal-discovery runs write their spec sets (gitignored)."""
    out = h41_rag_output_dir() / "signal_specs"
    out.mkdir(parents=True, exist_ok=True)
    return out
