"""Persistent corpus index: a Chroma vector collection plus parquet tables for BM25.

Layout under the index directory (``paths.vector_index_dir()`` by default):

- ``chroma/``: the Chroma collection, cosine space, E5 vectors computed here.
- ``chunks.parquet``: one row per distinct chunk (the BM25 corpus and the
  metadata the retriever returns).
- ``occurrences.parquet``: one row per (chunk, source file), so reprinted text
  can still be traced to every release that carried it.

Distinct text, first appearance. H.4.1 reprints the same footnotes for years.
Indexing every copy would fill every top-k with one paragraph, so each distinct
text (per document family) is stored once and dated by its first appearance.
That date is when the text first became public, so filtering on it is leak-safe.
The occurrences table is never returned with search hits, because "how many
later releases repeated this" is information from after the first date.

Upserts are idempotent: chunk ids are content hashes, and chunks already in the
collection are not re-embedded, so adding a week of filings embeds only new text.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_COLLECTION = "h41_corpus_e5_base"
DEFAULT_EMBEDDING_MODEL = "intfloat/e5-base"
_WS = re.compile(r"\s+")
CHUNK_COLUMNS = ["chunk_id", "text", "doc_family", "doc_type", "source_file", "file_date", "section", "page"]
OCCURRENCE_COLUMNS = ["chunk_id", "source_file", "file_date", "page"]


@dataclass(frozen=True)
class CorpusChunk:
    """One chunk occurrence as produced by a loader or extractor.

    ``doc_family`` groups documents that reprint each other (``"h41"``, ``"fomc"``),
    and is the scope within which identical text is treated as one chunk.
    ``file_date`` is ``YYYYMMDDHHMM`` or ``None`` (excluded by any date filter).
    """

    text: str
    doc_family: str
    doc_type: str
    source_file: str
    file_date: int | None
    section: str = "unlabeled"
    page: int | None = None


def normalize_text(text: str) -> str:
    return _WS.sub(" ", text).strip()


def chunk_id_for(doc_family: str, text: str) -> str:
    """Content hash: the same text in the same family always gets the same id."""
    return hashlib.sha1(f"{doc_family}\x1f{normalize_text(text)}".encode()).hexdigest()


def collapse_occurrences(chunks: Iterable[CorpusChunk]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split occurrences into (distinct chunks dated by first appearance, all occurrences).

    For each distinct text, the earliest dated occurrence supplies the date,
    source file, section and page. Undated occurrences only win when no dated
    one exists, so an undated copy can never make a text look older.
    """
    rows = []
    for c in chunks:
        text = normalize_text(c.text)
        if not text:
            continue
        rows.append({**asdict(c), "text": text, "chunk_id": chunk_id_for(c.doc_family, text)})
    if not rows:
        return pd.DataFrame(columns=CHUNK_COLUMNS), pd.DataFrame(columns=OCCURRENCE_COLUMNS)
    occ = pd.DataFrame(rows)
    occ["file_date"] = occ["file_date"].astype("Int64")
    occ["page"] = occ["page"].astype("Int64")
    first = (
        occ.sort_values(["file_date", "source_file"], na_position="last", kind="stable")
        .drop_duplicates("chunk_id", keep="first")
        .reset_index(drop=True)
    )
    occurrences = occ[OCCURRENCE_COLUMNS].drop_duplicates(["chunk_id", "source_file"]).reset_index(drop=True)
    return first[CHUNK_COLUMNS], occurrences


class E5Embedder:
    """sentence-transformers E5 wrapper with the ``passage:`` / ``query:`` prefixes E5 was trained with.

    Vectors are L2-normalized, so cosine similarity equals the dot product.
    ``offline=True`` stops Hugging Face from making network calls; the model must
    then already be in the local cache (see ``RAGtools/running_the_pipeline.md``).
    """

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL, offline: bool = True, batch_size: int = 64) -> None:
        if offline:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415 -- heavy import

        self.model_name = model_name
        self.batch_size = batch_size
        self._model = SentenceTransformer(model_name)

    def embed_passages(self, texts: Sequence[str], show_progress: bool = False) -> np.ndarray:
        return np.asarray(
            self._model.encode(
                [f"passage: {t}" for t in texts],
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=show_progress,
            )
        )

    def embed_query(self, text: str) -> np.ndarray:
        return np.asarray(self._model.encode([f"query: {text}"], normalize_embeddings=True))[0]


class CorpusIndex:
    """Read/write access to the persisted vector collection and its parquet tables."""

    def __init__(
        self,
        index_dir: Path,
        embedder: Any | None = None,
        collection_name: str = DEFAULT_COLLECTION,
    ) -> None:
        import chromadb  # noqa: PLC0415

        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._embedder = embedder
        self._client = chromadb.PersistentClient(path=str(self.index_dir / "chroma"))
        self._collection = self._open_collection()

    @property
    def embedder(self) -> Any:
        if self._embedder is None:
            self._embedder = E5Embedder(self._collection.metadata.get("embedding_model", DEFAULT_EMBEDDING_MODEL))
        return self._embedder

    def _open_collection(self) -> Any:
        model = getattr(self._embedder, "model_name", DEFAULT_EMBEDDING_MODEL)
        collection = self._client.get_or_create_collection(
            self.collection_name, metadata={"hnsw:space": "cosine", "embedding_model": model}
        )
        stored = (collection.metadata or {}).get("embedding_model")
        if self._embedder is not None and stored and stored != model:
            raise ValueError(
                f"Collection {self.collection_name!r} was built with {stored!r}, not {model!r}. "
                "Vectors from different models are not comparable; rebuild with reset() or use the original model."
            )
        return collection

    @property
    def chunks_path(self) -> Path:
        return self.index_dir / "chunks.parquet"

    @property
    def occurrences_path(self) -> Path:
        return self.index_dir / "occurrences.parquet"

    def count(self) -> int:
        return int(self._collection.count())

    def query_similar(self, text: str, n: int, where: dict[str, Any] | None = None) -> list[tuple[str, float]]:
        """``(chunk_id, cosine similarity)`` for the ``n`` nearest chunks matching the Chroma ``where`` filter."""
        vector = self.embedder.embed_query(text)
        res = self._collection.query(
            query_embeddings=[vector.tolist()], n_results=n, where=where, include=["distances"]
        )
        return [(cid, 1.0 - float(d)) for cid, d in zip(res["ids"][0], res["distances"][0], strict=True)]

    def get_embeddings(self, chunk_ids: Sequence[str], batch_size: int = 5000) -> np.ndarray:
        """Return the stored vectors for ``chunk_ids``, in the given order (no re-embedding)."""
        vectors: dict[str, Any] = {}
        ids = list(chunk_ids)
        for start in range(0, len(ids), batch_size):
            res = self._collection.get(ids=ids[start : start + batch_size], include=["embeddings"])
            vectors.update(zip(res["ids"], res["embeddings"], strict=True))
        missing = [cid for cid in ids if cid not in vectors]
        if missing:
            raise KeyError(f"{len(missing)} chunk ids are not in the collection, e.g. {missing[0]}")
        return np.asarray([vectors[cid] for cid in ids], dtype=np.float32)

    def load_chunks(self) -> pd.DataFrame:
        if not self.chunks_path.exists():
            return pd.DataFrame(columns=CHUNK_COLUMNS)
        return pd.read_parquet(self.chunks_path)

    def load_occurrences(self) -> pd.DataFrame:
        if not self.occurrences_path.exists():
            return pd.DataFrame(columns=OCCURRENCE_COLUMNS)
        return pd.read_parquet(self.occurrences_path)

    def reset(self) -> None:
        """Delete the collection and both tables."""
        self._client.delete_collection(self.collection_name)
        for path in (self.chunks_path, self.occurrences_path):
            path.unlink(missing_ok=True)
        self._collection = self._open_collection()

    def add(self, chunks: Iterable[CorpusChunk], batch_size: int = 512, show_progress: bool = True) -> int:
        """Add chunk occurrences; embed and store only texts not already indexed. Returns the number embedded.

        A text already indexed keeps its stored first-appearance date unless the
        new batch contains an earlier occurrence, in which case the stored row
        and vector metadata are moved back to that earlier date.
        """
        new_first, new_occ = collapse_occurrences(chunks)
        old_chunks = self.load_chunks()
        combined_first, _ = _merge_first(old_chunks, new_first)
        known = set(old_chunks["chunk_id"])
        to_embed = combined_first[~combined_first["chunk_id"].isin(known)]
        redated = _redated(old_chunks, combined_first)

        for start in range(0, len(to_embed), batch_size):
            batch = to_embed.iloc[start : start + batch_size]
            vectors = self.embedder.embed_passages(batch["text"].tolist())
            self._collection.upsert(
                ids=batch["chunk_id"].tolist(),
                embeddings=vectors.tolist(),
                documents=batch["text"].tolist(),
                metadatas=[_chroma_metadata(row) for row in batch.to_dict("records")],
            )
            if show_progress:
                print(f"  embedded {min(start + batch_size, len(to_embed))}/{len(to_embed)} new chunks")
        if len(redated):
            self._collection.update(
                ids=redated["chunk_id"].tolist(),
                metadatas=[_chroma_metadata(row) for row in redated.to_dict("records")],
            )

        combined_first.to_parquet(self.chunks_path, index=False)
        occurrences = (
            pd.concat([self.load_occurrences(), new_occ], ignore_index=True)
            .drop_duplicates(["chunk_id", "source_file"])
            .reset_index(drop=True)
        )
        occurrences.to_parquet(self.occurrences_path, index=False)
        return len(to_embed)


def _merge_first(old: pd.DataFrame, new: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    both = pd.concat([old, new], ignore_index=True)
    both["file_date"] = both["file_date"].astype("Int64")
    both["page"] = both["page"].astype("Int64")
    first = (
        both.sort_values(["file_date", "source_file"], na_position="last", kind="stable")
        .drop_duplicates("chunk_id", keep="first")
        .reset_index(drop=True)
    )
    return first[CHUNK_COLUMNS], both


def _redated(old: pd.DataFrame, combined: pd.DataFrame) -> pd.DataFrame:
    if old.empty:
        return combined.iloc[0:0]
    merged = combined.merge(old[["chunk_id", "file_date", "source_file"]], on="chunk_id", suffixes=("", "_old"))
    changed = (merged["source_file"] != merged["source_file_old"]) | (
        merged["file_date"].astype("Int64").ne(merged["file_date_old"].astype("Int64")).fillna(True)
    )
    return merged.loc[changed, CHUNK_COLUMNS]


def _chroma_metadata(row: dict[str, Any]) -> dict[str, Any]:
    """Chroma metadata cannot hold None, so missing values are omitted (and then fail any date filter)."""
    meta: dict[str, Any] = {
        "doc_family": row["doc_family"],
        "doc_type": row["doc_type"],
        "source_file": row["source_file"],
        "section": row["section"],
    }
    if pd.notna(row["file_date"]):
        meta["file_date"] = int(row["file_date"])
    if pd.notna(row["page"]):
        meta["page"] = int(row["page"])
    return meta
