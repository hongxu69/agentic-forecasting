"""Build or update the persisted vector index (Chroma + BM25 tables) over the document corpus.

Indexes three sources:

1. **H.4.1 narrative chunks** from ``h41_pdfs/``. Reads Phase B's chunk cache
   (``data/h41_rag/_narrative_chunks_cache.parquet``) when it exists, otherwise
   extracts with ``narrative_extraction.py``. H.4.1 is released on its stated
   date at 4:30 p.m. Eastern, so chunks are dated ``YYYYMMDD1630``.
2. **Other documents** in ``implementations/BAA10Y_forecasting/unstructured_data/``
   (or ``--extra-dir``): PDF, DOCX, PPTX, TXT/MD, HTML and audio, loaded by
   ``document_loaders.py`` and split by ``semantic_chunking.py``.
3. **H.4.1 table-line labels** from the table store (``build_table_store.py``),
   when it exists: one short chunk per distinct line ("H.4.1 table line:
   Factors Affecting Reserve Balances > Loans > Bank Term Funding Program"),
   family ``h41_table``, dated by the filing where the line first appeared. This
   lets the retriever discover which lines exist; their numbers stay in the
   table store.

Re-running is incremental: only text not already in the index is embedded.
``--rebuild`` starts from an empty index.

Usage (nested venv, see ``RAGtools/running_the_pipeline.md``)::

    .venv/Scripts/python.exe src/baa10y_forecasting/rag/build_vector_index.py [--rebuild] [--h41-limit N]
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Iterator
from pathlib import Path


os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402

from baa10y_forecasting.rag.corpus_index import CorpusChunk, CorpusIndex  # noqa: E402
from baa10y_forecasting.rag.document_loaders import iter_supported_files, load_document  # noqa: E402
from baa10y_forecasting.rag.narrative_extraction import extract_narrative_chunks  # noqa: E402
from baa10y_forecasting.rag.paths import (  # noqa: E402
    extra_documents_dir,
    h41_pdfs_dir,
    h41_rag_output_dir,
    vector_index_dir,
)
from baa10y_forecasting.rag.semantic_chunking import semantic_chunk_document  # noqa: E402
from baa10y_forecasting.rag.table_store import TableStore, describe_line  # noqa: E402


H41_RELEASE_TIME = "1630"  # 4:30 p.m. Eastern, the H.4.1 publication time


def _h41_frame(limit: int | None) -> pd.DataFrame:
    cache = h41_rag_output_dir() / "_narrative_chunks_cache.parquet"
    pdf_paths = sorted(h41_pdfs_dir().glob("h41_*.pdf"))
    if cache.exists():
        df = pd.read_parquet(cache)
        print(f"H.4.1: using chunk cache {cache.name} ({len(df)} chunks, {df['release_date'].nunique()} filings)")
    else:
        print(f"H.4.1: no chunk cache; extracting narrative chunks from {len(pdf_paths)} filings...")
        rows = []
        for i, path in enumerate(pdf_paths, start=1):
            try:
                rows += [c.__dict__ for c in extract_narrative_chunks(path)]
            except Exception as exc:  # noqa: BLE001 -- keep going; a few source PDFs are known to be unreadable
                print(f"  WARNING: {path.name} failed: {type(exc).__name__}: {exc}")
            if i % 200 == 0:
                print(f"  processed {i}/{len(pdf_paths)}")
        df = pd.DataFrame(rows, columns=["release_date", "page", "text"])
    if limit:
        keep = sorted(df["release_date"].unique())[:limit]
        df = df[df["release_date"].isin(keep)]
        print(f"H.4.1: limited to the first {limit} filings ({len(df)} chunks)")
    return df


def h41_chunks(limit: int | None = None) -> Iterator[CorpusChunk]:
    for row in _h41_frame(limit).itertuples(index=False):
        ymd = str(row.release_date).replace("-", "")
        yield CorpusChunk(
            text=row.text,
            doc_family="h41",
            doc_type="pdf",
            source_file=f"h41_{ymd}.pdf",
            file_date=int(ymd + H41_RELEASE_TIME),
            section="narrative",
            page=int(row.page),
        )


def _family_for(name: str) -> str:
    lower = name.lower()
    return "fomc" if "fomc" in lower or lower.startswith("monetary") else "other"


def extra_chunks(directory: Path, max_chars: int = 1200) -> Iterator[CorpusChunk]:
    if not directory.is_dir():
        print(f"Other documents: {directory} not found, skipped")
        return
    files = iter_supported_files(directory)
    print(f"Other documents: {len(files)} supported files in {directory}")
    for path in files:
        try:
            doc = load_document(path)
        except Exception as exc:  # noqa: BLE001
            print(f"  WARNING: {path.name} failed: {type(exc).__name__}: {exc}")
            continue
        if doc.file_date is None:
            print(f"  NOTE: {path.name} has no release date; it will be excluded from date-filtered searches")
        chunks = semantic_chunk_document(doc.text, max_chars=max_chars)
        print(f"  {path.name}: {doc.doc_type}, file_date={doc.file_date}, {len(chunks)} chunks")
        for c in chunks:
            yield CorpusChunk(
                text=c.text,
                doc_family=_family_for(path.name),
                doc_type=doc.doc_type,
                source_file=path.name,
                file_date=doc.file_date,
                section=c.section,
            )


def table_line_chunks() -> Iterator[CorpusChunk]:
    store = TableStore()
    if not store.exists():
        print("Table lines: no table store yet (run build_table_store.py); skipped")
        return
    catalog = store.catalog()
    print(f"Table lines: {len(catalog)} distinct lines from the table store")
    for row in catalog.itertuples(index=False):
        ymd = row.first_release.strftime("%Y%m%d")
        yield CorpusChunk(
            text=describe_line(row.table_key, row.path),
            doc_family="h41_table",
            doc_type="pdf",
            source_file=f"h41_{ymd}.pdf",
            file_date=int(ymd + H41_RELEASE_TIME),
            section=row.table_key,
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rebuild", action="store_true", help="delete the existing index first")
    parser.add_argument("--h41-limit", type=int, default=None, help="index only the first N H.4.1 filings (smoke run)")
    parser.add_argument("--skip-h41", action="store_true")
    parser.add_argument("--skip-extra", action="store_true")
    parser.add_argument("--skip-table-lines", action="store_true")
    parser.add_argument("--extra-dir", type=Path, default=None)
    parser.add_argument("--index-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    index = CorpusIndex(args.index_dir or vector_index_dir())
    if args.rebuild:
        print(f"Rebuilding: clearing {index.index_dir}")
        index.reset()

    chunks: list[CorpusChunk] = []
    if not args.skip_h41:
        chunks += list(h41_chunks(args.h41_limit))
    if not args.skip_extra:
        chunks += list(extra_chunks(args.extra_dir or extra_documents_dir()))
    if not args.skip_table_lines:
        chunks += list(table_line_chunks())
    print(f"Indexing {len(chunks)} chunk occurrences into {index.index_dir} ...")
    embedded = index.add(chunks)

    table = index.load_chunks()
    dated = table["file_date"].dropna()
    print(
        f"Done: embedded {embedded} new chunks; collection now holds {index.count()} distinct chunks "
        f"({len(index.load_occurrences())} occurrences)."
    )
    print(table.groupby("doc_family").size().rename("distinct chunks").to_string())
    if len(dated):
        print(
            f"Date range: {int(dated.min())} to {int(dated.max())}; undated chunks: {table['file_date'].isna().sum()}"
        )


if __name__ == "__main__":
    main()
