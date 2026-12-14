"""Hybrid (vector + BM25) retrieval over a :class:`CorpusIndex`, with a leak-safe date filter.

Productionized from ``00_RagPrototype.ipynb``, with three fixes:

- **The date filter applies to both retrievers.** The prototype filtered only the
  Chroma side, so BM25 could return text published after the as-of date. Here
  BM25 is built over the eligible chunks only, which also keeps later documents
  out of its IDF term weights.
- **The fusion is real.** The prototype's fallback ``EnsembleRetriever`` silently
  returned only the first retriever's results when the LangChain class failed to
  import. Here results are combined with weighted reciprocal-rank fusion (RRF),
  the same rule LangChain's ensemble retriever uses.
- **Confidence is reported on every search**, not only on the vector-only path.

Confidence is the mean cosine similarity of the top vector hits. E5 similarities
are compressed into a narrow band (unrelated text still scores about 0.7), so the
threshold is calibrated on this corpus rather than reusing the prototype's 0.4,
which E5 never falls below. See ``RAGtools/running_the_pipeline.md``.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from baa10y_forecasting.rag.corpus_index import CorpusIndex
from baa10y_forecasting.rag.narrative_scoring import tokenize


DEFAULT_CONFIDENCE_THRESHOLD = 0.80


def normalize_date_bound(value: Any, is_upper: bool) -> int | None:
    """Turn a date bound into ``YYYYMMDDHHMM``.

    Accepts ``None``, ``date``/``datetime``/``pd.Timestamp``, ``"YYYY-MM-DD"``,
    ``YYYYMMDD`` (int or str: the whole day, i.e. 23:59 for an upper bound and
    00:00 for a lower one) or ``YYYYMMDDHHMM`` (used as given).
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        return int(value.strftime("%Y%m%d%H%M"))
    if isinstance(value, date):
        return int(value.strftime("%Y%m%d") + ("2359" if is_upper else "0000"))
    text = str(value).strip().replace("-", "")
    if len(text) == 8 and text.isdigit():
        return int(text + ("2359" if is_upper else "0000"))
    if len(text) == 12 and text.isdigit():
        return int(text)
    raise ValueError(f"Unrecognised date bound {value!r}; use YYYY-MM-DD, YYYYMMDD, YYYYMMDDHHMM or a date.")


@dataclass(frozen=True)
class RetrievalHit:
    chunk_id: str
    text: str
    doc_family: str
    doc_type: str
    source_file: str
    file_date: int | None
    section: str
    page: int | None
    score: float
    vector_similarity: float | None
    vector_rank: int | None
    bm25_rank: int | None


@dataclass
class RetrievalResult:
    query: str
    hits: list[RetrievalHit]
    confidence: float
    needs_web_search: bool
    eligible_chunks: int
    filters: dict[str, Any] = field(default_factory=dict)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([h.__dict__ for h in self.hits])


def eligible_mask(
    chunks: pd.DataFrame,
    date_before: int | None,
    date_after: int | None,
    doc_families: Sequence[str] | None,
) -> pd.Series:
    """Which chunks a search may see. Undated chunks fail any date bound."""
    mask = pd.Series(True, index=chunks.index)
    dates = chunks["file_date"].astype("Int64")
    if date_before is not None:
        mask &= (dates <= date_before).fillna(False)
    if date_after is not None:
        mask &= (dates >= date_after).fillna(False)
    if doc_families:
        mask &= chunks["doc_family"].isin(list(doc_families))
    return mask.astype(bool)


def rrf_fuse(rankings: Sequence[Sequence[str]], weights: Sequence[float], rrf_k: int = 60) -> list[tuple[str, float]]:
    """Weighted reciprocal-rank fusion: score(id) = sum of weight / (rrf_k + rank), ranks from 1."""
    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + weight / (rrf_k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class HybridRetriever:
    """Search a :class:`CorpusIndex` by meaning (vectors) and by exact terms (BM25).

    Parameters
    ----------
    index : CorpusIndex
        The persisted corpus.
    vector_weight, bm25_weight : float
        RRF weights; the prototype's 0.5 / 0.5 by default.
    confidence_threshold : float
        Below this mean top-vector similarity, ``needs_web_search`` is set.
    candidates : int
        How many results each retriever contributes before fusion.
    """

    def __init__(
        self,
        index: CorpusIndex,
        vector_weight: float = 0.5,
        bm25_weight: float = 0.5,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        confidence_top_n: int = 3,
        candidates: int = 50,
        rrf_k: int = 60,
        bm25_cache_size: int = 8,
    ) -> None:
        self.index = index
        self.weights = (vector_weight, bm25_weight)
        self.confidence_threshold = confidence_threshold
        self.confidence_top_n = confidence_top_n
        self.candidates = candidates
        self.rrf_k = rrf_k
        self._chunks = index.load_chunks().reset_index(drop=True)
        self._row_by_id = {cid: i for i, cid in enumerate(self._chunks["chunk_id"])}
        self._bm25_cache: OrderedDict[tuple[Any, ...], tuple[BM25Okapi, np.ndarray]] = OrderedDict()
        self._bm25_cache_size = bm25_cache_size

    def _bm25_for(self, key: tuple[Any, ...], mask: pd.Series) -> tuple[BM25Okapi, np.ndarray]:
        if key in self._bm25_cache:
            self._bm25_cache.move_to_end(key)
            return self._bm25_cache[key]
        rows = np.flatnonzero(mask.to_numpy())
        bm25 = BM25Okapi([tokenize(t) for t in self._chunks["text"].iloc[rows]])
        self._bm25_cache[key] = (bm25, rows)
        if len(self._bm25_cache) > self._bm25_cache_size:
            self._bm25_cache.popitem(last=False)
        return bm25, rows

    def search(
        self,
        query: str,
        k: int = 5,
        date_before: Any = None,
        date_after: Any = None,
        doc_families: Sequence[str] | None = None,
    ) -> RetrievalResult:
        """Top ``k`` chunks for ``query`` among chunks first published within the date bounds.

        For a forecast made at ``as_of``, pass ``date_before=as_of``: nothing
        published after it can be returned or influence the ranking.
        """
        upper = normalize_date_bound(date_before, is_upper=True)
        lower = normalize_date_bound(date_after, is_upper=False)
        families = tuple(sorted(doc_families)) if doc_families else None
        filters = {"date_before": upper, "date_after": lower, "doc_families": families}
        mask = eligible_mask(self._chunks, upper, lower, families)
        n_eligible = int(mask.sum())
        if n_eligible == 0:
            return RetrievalResult(query, [], 0.0, True, 0, filters)
        n = min(self.candidates, n_eligible)

        clauses: list[dict[str, Any]] = []
        if upper is not None:
            clauses.append({"file_date": {"$lte": upper}})
        if lower is not None:
            clauses.append({"file_date": {"$gte": lower}})
        if families:
            clauses.append({"doc_family": {"$in": list(families)}})
        where = None if not clauses else clauses[0] if len(clauses) == 1 else {"$and": clauses}
        vector_hits = self.index.query_similar(query, n, where)
        similarity = dict(vector_hits)

        bm25, rows = self._bm25_for((upper, lower, families), mask)
        scores = bm25.get_scores(tokenize(query))
        top = np.argsort(-scores, kind="stable")[:n]
        bm25_ids = [self._chunks.at[rows[i], "chunk_id"] for i in top if scores[i] > 0]

        vector_ids = [cid for cid, _ in vector_hits]
        fused = rrf_fuse([vector_ids, bm25_ids], self.weights, self.rrf_k)[:k]
        vector_rank = {cid: r for r, cid in enumerate(vector_ids, start=1)}
        bm25_rank = {cid: r for r, cid in enumerate(bm25_ids, start=1)}

        hits = []
        for cid, score in fused:
            row = self._chunks.iloc[self._row_by_id[cid]]
            hits.append(
                RetrievalHit(
                    chunk_id=cid,
                    text=row["text"],
                    doc_family=row["doc_family"],
                    doc_type=row["doc_type"],
                    source_file=row["source_file"],
                    file_date=None if pd.isna(row["file_date"]) else int(row["file_date"]),
                    section=row["section"],
                    page=None if pd.isna(row["page"]) else int(row["page"]),
                    score=score,
                    vector_similarity=similarity.get(cid),
                    vector_rank=vector_rank.get(cid),
                    bm25_rank=bm25_rank.get(cid),
                )
            )
        top_sims = [s for _, s in vector_hits[: self.confidence_top_n]]
        confidence = float(np.mean(top_sims)) if top_sims else 0.0
        return RetrievalResult(query, hits, confidence, confidence < self.confidence_threshold, n_eligible, filters)

    def releases_containing(self, chunk_id: str, date_before: Any = None) -> pd.DataFrame:
        """Every source file that carried this chunk, up to ``date_before`` (leak-safe)."""
        occ = self.index.load_occurrences()
        occ = occ[occ["chunk_id"] == chunk_id]
        upper = normalize_date_bound(date_before, is_upper=True)
        if upper is not None:
            occ = occ[(occ["file_date"].astype("Int64") <= upper).fillna(False)]
        return occ.sort_values("file_date").reset_index(drop=True)
