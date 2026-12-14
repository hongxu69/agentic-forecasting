"""The signal-discovery agent's tools, bound to one discovery cut-off.

:func:`make_discovery_tools` returns plain Python functions that ADK registers as
function tools (name, docstring and typed parameters become the tool schema).
Each one closes over the run's cut-off date and passes it to the RAG worker, so
the model has no way to ask for documents or numbers published later.

Tools return compact JSON strings: the model reads them, so size matters more
than completeness.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from baa10y_forecasting.rag.signal_specs import MAX_SPECS, SignalSpec, SignalSpecSet
from pydantic import ValidationError

from .rag_client import RagWorkerClient, RagWorkerError


@dataclass
class DiscoverySession:
    """What one run's tools share: the worker, the cut-off, a call log and the accepted submission."""

    client: RagWorkerClient
    cutoff: date
    tool_log: list[dict[str, Any]] = field(default_factory=list)
    checked: dict[str, dict[str, Any]] = field(default_factory=dict)
    submission: SignalSpecSet | None = None

    @property
    def as_of(self) -> str:
        return self.cutoff.isoformat()

    def log(self, tool: str, args: dict[str, Any], ok: bool, note: str = "") -> None:
        self.tool_log.append({"tool": tool, "args": args, "ok": ok, "note": note[:300]})


def _dump(obj: Any) -> str:
    return json.dumps(obj, default=str, separators=(",", ":"))


def _validation_message(exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:8])


def make_discovery_tools(session: DiscoverySession) -> list[Callable[..., str]]:  # noqa: PLR0915
    """Build the five tools for one run. Their docstrings are what the model reads."""

    def search_filings(query: str, families: str = "h41,fomc", k: int = 6) -> str:
        """Search H.4.1 filing text and FOMC documents published before the cut-off (hybrid vector + BM25).

        Args:
            query: What you are looking for, in plain words (e.g. "emergency lending to money market funds").
            families: Comma-separated document families: "h41" (filing narrative and footnotes),
                "fomc" (FOMC statements), "h41_table" (names of table lines). Default "h41,fomc".
            k: Number of passages to return (1-10).

        Returns
        -------
            JSON with passages (file_date as YYYYMMDDHHMM, source_file, text excerpt) and a confidence
            score; confidence below 0.80 means the corpus has nothing close to the query.
        """
        args = {"query": query, "families": families, "k": k}
        fams = [f.strip() for f in families.split(",") if f.strip()]
        try:
            res = session.client.call(
                "search", query=query, as_of=session.as_of, k=max(1, min(int(k), 10)), families=fams
            )
        except RagWorkerError as exc:
            session.log("search_filings", args, False, str(exc))
            return _dump({"error": str(exc)})
        session.log("search_filings", args, True, f"{len(res['hits'])} hits, confidence {res['confidence']}")
        return _dump(res)

    def find_table_lines(words: str, table_key: str = "") -> str:
        """List H.4.1 table lines whose label path contains all the given words, as of the cut-off.

        Args:
            words: Words that must all appear in the line's path (e.g. "commercial paper", "primary credit").
            table_key: Optional table filter, one of factors_affecting_reserves, memorandum_items,
                maturity_distribution, consolidated_condition, condition_by_bank, fr_notes_collateral,
                mbs_supplement, facility_llc.

        Returns
        -------
            JSON list: table_key, full path, label, first and last release dates, number of filings,
            latest value (millions of dollars) and column names. The same item often appears under
            different paths or labels in different eras; a signal should list every alias.
        """
        args = {"words": words, "table_key": table_key}
        try:
            res = session.client.call("find_lines", words=words, as_of=session.as_of, table_key=table_key)
        except RagWorkerError as exc:
            session.log("find_table_lines", args, False, str(exc))
            return _dump({"error": str(exc)})
        session.log("find_table_lines", args, True, f"{len(res)} lines")
        return _dump(res)

    def inspect_table_line(table_key: str, labels: str, path: str = "", column: str = "", table_title: str = "") -> str:
        """Summarize one table line's weekly history up to the cut-off.

        Args:
            table_key: The table, as returned by find_table_lines.
            labels: Row label, or several era-specific wordings separated by "|".
            path: Full "Parent > Child" path, only if a label is ambiguous within a filing.
            column: Column name (e.g. "week_avg", "wednesday"); empty means the table's primary column.
            table_title: Fragment of the table title (needed for facility_llc tables).

        Returns
        -------
            JSON with the matched paths, number of weeks, first/last week, min and max with their weeks,
            and year-end values.
        """
        label_list = [x.strip() for x in labels.split("|") if x.strip()]
        args = {
            "table_key": table_key,
            "labels": label_list,
            "path": path,
            "column": column,
            "table_title": table_title,
        }
        try:
            res = session.client.call("line_summary", as_of=session.as_of, **args)
        except RagWorkerError as exc:
            session.log("inspect_table_line", args, False, str(exc))
            return _dump({"error": str(exc)})
        session.log("inspect_table_line", args, True, f"{res.get('n_weeks', 0)} weeks")
        return _dump(res)

    def check_signal(spec_json: str) -> str:
        """Validate one signal spec, build its weekly series up to the cut-off and screen it.

        Args:
            spec_json: One SignalSpec as a JSON object (see output_schema in the task).

        Returns
        -------
            JSON: validation errors to fix, or diagnostics: number of weeks, coverage, value quantiles,
            and for 5- and 21-business-day horizons the rank correlation with the later BAA10Y change
            (multiplied by expected_sign, so positive = as hypothesized) and with its absolute size.
            In-sample screening only; correlations near 0.1 or below are noise.
        """
        try:
            spec = SignalSpec.model_validate_json(spec_json)
        except ValidationError as exc:
            msg = _validation_message(exc)
            session.log("check_signal", {"spec": spec_json[:200]}, False, msg)
            return _dump({"valid": False, "errors": msg})
        late = [e.source_file for e in spec.evidence if e.file_date > int(session.cutoff.strftime("%Y%m%d") + "2359")]
        if late:
            session.log("check_signal", {"name": spec.name}, False, "late evidence")
            return _dump({"valid": False, "errors": f"evidence published after the cut-off {session.cutoff}: {late}"})
        try:
            diag = session.client.call("check_spec", spec=spec.model_dump(mode="json"), cutoff=session.as_of)
        except RagWorkerError as exc:
            session.log("check_signal", {"name": spec.name}, False, str(exc))
            return _dump({"valid": False, "errors": f"could not build the series: {exc}"})
        session.checked[spec.name] = diag
        session.log("check_signal", {"name": spec.name}, True, f"{diag.get('n_weeks', 0)} weeks")
        return _dump({"valid": True, "diagnostics": diag})

    def submit_signal_specs(specs_json: str) -> str:
        """Submit the final set of signal specs. Call once, after checking every spec with check_signal.

        Args:
            specs_json: A SignalSpecSet JSON object: {"cutoff": "<the cut-off date>", "specs": [...],
                "notes": "..."}, with at most the allowed number of specs.

        Returns
        -------
            "accepted" with the spec names, or the errors to fix before submitting again.
        """
        try:
            spec_set = SignalSpecSet.model_validate_json(specs_json)
        except ValidationError as exc:
            msg = _validation_message(exc)
            session.log("submit_signal_specs", {}, False, msg)
            return _dump({"accepted": False, "errors": msg})
        problems = []
        if spec_set.cutoff != session.cutoff:
            problems.append(f"cutoff must be {session.cutoff}, got {spec_set.cutoff}")
        for spec in spec_set.specs:
            diag = session.checked.get(spec.name)
            if diag is None:
                try:
                    diag = session.client.call("check_spec", spec=spec.model_dump(mode="json"), cutoff=session.as_of)
                except RagWorkerError as exc:
                    problems.append(f"{spec.name}: could not build the series: {exc}")
                    continue
                session.checked[spec.name] = diag
            if not diag.get("n_weeks"):
                problems.append(f"{spec.name}: no values before the cut-off")
        if problems:
            session.log("submit_signal_specs", {}, False, "; ".join(problems))
            return _dump({"accepted": False, "errors": problems})
        session.submission = spec_set
        names = [s.name for s in spec_set.specs]
        session.log("submit_signal_specs", {"names": names}, True)
        return _dump({"accepted": True, "names": names, "max_specs": MAX_SPECS})

    return [search_filings, find_table_lines, inspect_table_line, check_signal, submit_signal_specs]
