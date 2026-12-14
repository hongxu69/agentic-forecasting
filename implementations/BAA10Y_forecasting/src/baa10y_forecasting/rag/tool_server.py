"""JSON-lines worker that serves the RAG stores to the signal-discovery agent.

The agent runs in the repo-root environment (Google ADK, ``aieng``); Chroma, BM25,
the E5 model and the table store live in this package's environment. Rather than
installing either stack into the other, the agent starts this script with this
package's interpreter and talks to it over stdin/stdout, one JSON object per line:

    request : {"op": "search", "args": {...}}
    response: {"ok": true, "result": ...}  or  {"ok": false, "error": "..."}

Every op that reads data takes ``as_of``; the agent-side client always fills it
with the discovery cut-off, so the model cannot ask for later data. Heavy objects
(retriever, E5 model, chunk vectors) load on first use and stay in memory.

Ops: ``ping``, ``search``, ``find_lines``, ``line_summary``, ``check_spec``.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any


os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402

from baa10y_forecasting.rag.signal_builder import SignalBuilder  # noqa: E402
from baa10y_forecasting.rag.signal_specs import SignalSpec  # noqa: E402
from baa10y_forecasting.rag.table_store import TableStore  # noqa: E402


EXCERPT_CHARS = 600


class ToolService:
    def __init__(self, store: TableStore | None = None, builder: SignalBuilder | None = None) -> None:
        self.store = store or TableStore()
        self.builder = builder or SignalBuilder(store=self.store)
        self._retriever: Any = None

    def _get_retriever(self) -> Any:
        if self._retriever is None:
            from baa10y_forecasting.rag.hybrid_retriever import HybridRetriever  # noqa: PLC0415

            self._retriever = HybridRetriever(self.builder.index)
        return self._retriever

    def ping(self) -> str:
        return "ok"

    def search(self, query: str, as_of: str, k: int = 6, families: list[str] | None = None) -> dict[str, Any]:
        res = self._get_retriever().search(query, k=k, date_before=as_of, doc_families=families or None)
        return {
            "confidence": round(res.confidence, 3),
            "needs_web_search": res.needs_web_search,
            "eligible_chunks": res.eligible_chunks,
            "hits": [
                {
                    "file_date": h.file_date,
                    "source_file": h.source_file,
                    "doc_family": h.doc_family,
                    "section": h.section,
                    "text": h.text[:EXCERPT_CHARS],
                }
                for h in res.hits
            ],
        }

    def find_lines(self, words: str, as_of: str, table_key: str = "", limit: int = 15) -> list[dict[str, Any]]:
        found = self.store.find_lines(words, as_of=as_of, table_key=table_key or None, limit=limit)
        return [
            {
                "table_key": r.table_key,
                "path": r.path,
                "label": r.label,
                "first_release": str(r.first_release.date()),
                "last_release": str(r.last_release.date()),
                "n_filings": int(r.n_filings),
                "n_with_numbers": int(r.n_parsed),
                "last_value": None if pd.isna(r.last_value) else float(r.last_value),
                "columns": list(r.columns) if r.columns is not None and not _isna(r.columns) else [],
            }
            for r in found.itertuples(index=False)
        ]

    def line_summary(
        self,
        table_key: str,
        labels: list[str],
        as_of: str,
        path: str = "",
        column: str = "",
        table_title: str = "",
    ) -> dict[str, Any]:
        frame = self.store.series(
            labels,
            path=path or None,
            table_key=table_key,
            table_title=table_title or None,
            column=column or None,
            as_of=as_of,
        )
        if frame.empty:
            return {"n_weeks": 0, "note": "no values before the cut-off for these labels/path"}
        v = frame.set_index("timestamp")["value"]
        yearly = v.groupby(v.index.year).last()
        return {
            "paths": sorted(frame["path"].unique().tolist()),
            "n_weeks": len(frame),
            "first_week": str(v.index[0].date()),
            "last_week": str(v.index[-1].date()),
            "latest": float(v.iloc[-1]),
            "min": {"value": float(v.min()), "week": str(v.idxmin().date())},
            "max": {"value": float(v.max()), "week": str(v.idxmax().date())},
            "year_end_values": {int(y): float(x) for y, x in yearly.items()},
        }

    def check_spec(self, spec: dict[str, Any], cutoff: str) -> dict[str, Any]:
        return self.builder.diagnose(SignalSpec.model_validate(spec), cutoff)

    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        op = request.get("op", "")
        if op not in {"ping", "search", "find_lines", "line_summary", "check_spec"}:
            return {"ok": False, "error": f"unknown op {op!r}"}
        try:
            return {"ok": True, "result": getattr(self, op)(**request.get("args", {}))}
        except Exception as exc:  # noqa: BLE001 -- report every failure to the caller, keep serving
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _isna(value: Any) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def main() -> None:
    out = sys.stdout
    sys.stdout = sys.stderr  # library prints must not corrupt the JSON channel
    service = ToolService()
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            response = service.handle(json.loads(line))
        except json.JSONDecodeError as exc:
            response = {"ok": False, "error": f"bad request: {exc}"}
        except Exception:  # noqa: BLE001
            response = {"ok": False, "error": traceback.format_exc(limit=3)}
        out.write(json.dumps(response, default=str) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
