"""Tests for the RAG vector index and hybrid retriever.

Run with the nested venv (see RAGtools/running_the_pipeline.md):
    .venv/Scripts/python.exe -m pytest tests/test_rag_retrieval.py
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from baa10y_forecasting.rag.corpus_index import CorpusChunk, CorpusIndex, collapse_occurrences  # noqa: E402
from baa10y_forecasting.rag.document_loaders import date_from_filename, date_from_text  # noqa: E402
from baa10y_forecasting.rag.hybrid_retriever import HybridRetriever, rrf_fuse  # noqa: E402
from baa10y_forecasting.rag.semantic_chunking import semantic_chunk_document  # noqa: E402


class FakeEmbedder:
    """Hashed bag-of-words vectors: deterministic, offline, and counts how many passages it embeds."""

    model_name = "fake-bow"

    def __init__(self) -> None:
        self.passages_embedded = 0

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(64)
        for tok in text.lower().split():
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % 64] += 1.0
        return v / (np.linalg.norm(v) or 1.0)

    def embed_passages(self, texts, show_progress=False):  # noqa: ANN001, ARG002
        self.passages_embedded += len(texts)
        return np.vstack([self._vec(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


def _chunk(text: str, source: str, date: int | None, family: str = "h41") -> CorpusChunk:
    return CorpusChunk(text=text, doc_family=family, doc_type="pdf", source_file=source, file_date=date)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("For release at 2:00 p.m. EDT September 17, 2025\nRecent indicators", 202509171400),
        ("For Release at\n4:30 P.M. Eastern time\nSeptember 18, 2008\nOn September 16", 200809181630),
        ("For release at 12 a.m. EST January 5, 2021", 202101050000),
        # The amendment, not the original adoption, is when this text became public.
        ("Adopted effective January 24, 2012; as amended effective August 22, 2025", 202508222359),
        ("No date anywhere in this text.", None),
    ],
)
def test_date_from_text(text: str, expected: int | None) -> None:
    assert date_from_text(text) == expected


def test_filename_dates_lean_late_to_avoid_look_ahead() -> None:
    # Only a month is known, so the document is treated as public at the month's last minute.
    assert date_from_filename("FOMC_LongerRunGoals_202508.pdf") == 202508312359
    assert date_from_filename("h41_20200326.pdf") == 202003262359
    assert date_from_filename("notes.pdf") is None


def test_reprinted_text_is_dated_by_first_dated_appearance() -> None:
    boiler = "The Federal Reserve extended credit under section 13(3)."
    first, occurrences = collapse_occurrences(
        [
            _chunk(boiler, "h41_20200402.pdf", 202004021630),
            _chunk(boiler, "undated.pdf", None),
            _chunk(boiler, "h41_20200326.pdf", 202003261630),
        ]
    )
    assert len(first) == 1
    assert first.loc[0, "file_date"] == 202003261630
    assert first.loc[0, "source_file"] == "h41_20200326.pdf"
    assert len(occurrences) == 3


@pytest.fixture
def index(tmp_path: Path) -> CorpusIndex:
    idx = CorpusIndex(tmp_path / "index", embedder=FakeEmbedder())
    idx.add(
        [
            _chunk("commercial paper funding facility credit stress", "h41_20081030.pdf", 200810301630),
            _chunk("reserve balances rose this week", "h41_20081106.pdf", 200811061630),
            _chunk("commercial paper funding facility credit stress expanded", "h41_20200326.pdf", 202003261630),
            _chunk("commercial paper funding facility undated note", "memo.pdf", None, family="other"),
        ],
        show_progress=False,
    )
    return idx


def test_date_filter_applies_to_both_vector_and_bm25(index: CorpusIndex) -> None:
    retriever = HybridRetriever(index, candidates=10)
    result = retriever.search("commercial paper funding facility", k=10, date_before="2008-12-31")
    assert {h.source_file for h in result.hits} <= {"h41_20081030.pdf", "h41_20081106.pdf"}
    assert "h41_20081030.pdf" in {h.source_file for h in result.hits}
    assert result.eligible_chunks == 2  # the 2020 chunk and the undated memo are invisible

    unfiltered = retriever.search("commercial paper funding facility", k=10)
    assert {"h41_20200326.pdf", "memo.pdf"} <= {h.source_file for h in unfiltered.hits}


def test_no_eligible_chunks_flags_web_search(index: CorpusIndex) -> None:
    result = HybridRetriever(index).search("anything", date_before="1999-01-01")
    assert result.hits == [] and result.needs_web_search and result.confidence == 0.0


def test_re_adding_known_text_embeds_nothing_but_can_redate_it(index: CorpusIndex) -> None:
    embedder = index.embedder
    before = embedder.passages_embedded
    # Same text found in an earlier filing: no new vector, but its first-appearance date moves back.
    embedded = index.add(
        [_chunk("reserve balances rose this week", "h41_20010104.pdf", 200101041630)], show_progress=False
    )
    assert embedded == 0 and embedder.passages_embedded == before
    hits = HybridRetriever(index).search("reserve balances rose", k=1, date_before="2001-12-31").hits
    assert [h.source_file for h in hits] == ["h41_20010104.pdf"]


def test_rrf_rewards_agreement_between_retrievers() -> None:
    fused = rrf_fuse([["a", "b"], ["c", "b"]], weights=[0.5, 0.5])
    assert fused[0][0] == "b"  # second in both lists beats first in only one


def test_semantic_chunks_respect_sections_and_keep_bullet_lists_whole() -> None:
    text = (
        "Intro paragraph.\n\nCredit Markets\n\n- spreads widened\n\n- issuance fell\n\n"
        "Monetary Policy\n\n" + "A long sentence about policy. " * 60
    )
    chunks = semantic_chunk_document(text, max_chars=300)
    assert [c.section for c in chunks][:2] == ["preamble", "Credit Markets"]
    assert chunks[1].text == "- spreads widened\n- issuance fell"
    policy = [c for c in chunks if c.section == "Monetary Policy"]
    assert len(policy) > 1 and all(len(c.text) <= 300 for c in policy)
