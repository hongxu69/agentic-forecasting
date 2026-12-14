"""BAA10Y signal-discovery agent: decides which H.4.1 disclosures become regime signals.

The forecasting agents consume covariates; this agent designs new ones. Given a
discovery cut-off, it searches the H.4.1 filings and FOMC documents published
before that date, finds the table lines and passages that carry information
about the credit regime, screens candidates, and submits a small set of
**signal specs** (``baa10y_forecasting.rag.signal_specs``). It never produces the
numbers: ``build_signal_series.py`` turns approved specs into weekly series,
deterministically, and ``data.py`` registers them as optional covariates.

Run it with :func:`run_signal_discovery` (async). See ``signalDiscoveryAgentDesc.md``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from aieng.forecasting.methods.agentic import build_adk_agent
from aieng.forecasting.methods.agentic.adk_runner import AdkTextRunner, AdkTextRunnerConfig
from aieng.forecasting.methods.agentic.agent_factory import AgentConfig
from aieng.forecasting.models import ADVANCED_MODEL
from baa10y_forecasting.rag.paths import signal_specs_dir
from baa10y_forecasting.rag.signal_specs import MAX_SPECS, SignalSpec, SignalSpecSet

from .rag_client import RagWorkerClient
from .tools import DiscoverySession, make_discovery_tools


AGENT_NAME = "baa10y_signal_discovery_agent"

# Signals the forecasting stack already has, so the agent proposes complements, not duplicates.
EXISTING_SIGNALS: dict[str, str] = {
    "reserve_balances_level_l1b": "Reserve balances with Federal Reserve Banks (Table 1 level)",
    "qt_intensity_l1b": "-1 x weekly change in securities held outright",
    "facility_stress_l1b": "sum of all non-routine Table 1 asset lines (ad hoc facilities)",
    "credit_stress_narrative_*_l1b": "fixed-query credit-stress score of each filing's text",
    "liquidity_narrative_*_l1b": "fixed-query liquidity-stress score of each filing's text",
    "intervention_narrative_*_l1b": "fixed-query intervention score of each filing's text",
    "market covariates": "VIX, HY OAS, 10y and 2y Treasury yields, 2s10s, fed funds, equity returns",
}


def _feedback_section(feedback: dict[str, Any] | None) -> str:
    if not feedback:
        return ""
    start, end = feedback["gate_window"]
    return f"""
## Feedback from the validation gate

An earlier round's signals were tested out of sample, on {start} to {end}; the task brief lists each one's verdict
under `previous_round`:
- keep: resubmit it unchanged (same name and spec).
- revise: the gate saw a partial effect, or the signal was inactive in that window. Change the transform, source or
  aliases, and give the revised signal a new name.
- drop: do not resubmit it or a near-copy of it.
These verdicts come from data after the cut-off. Use them only to judge which of your designs worked, not to pick
table lines for how they behaved after the cut-off. The cut-off rules above still apply to every tool call and to
your evidence. The next gate run will use a window later than {end}.
"""


def build_instruction(cutoff: date, feedback: dict[str, Any] | None = None) -> str:
    return f"""\
## Role

You are a research analyst designing leading indicators of credit-regime shifts for the BAA10Y spread
(Moody's Baa corporate yield minus the 10-year Treasury yield). Your raw material is the Federal Reserve's
weekly H.4.1 release (balance-sheet tables, footnotes and notices) and FOMC statements.

## The cut-off: {cutoff.isoformat()}

Every tool only shows documents and numbers published on or before {cutoff.isoformat()}. Work as if today were
that date. You know how later history went; do not use it. Justify each signal only with mechanisms and with
evidence you retrieved through the tools, and cite that evidence. Do not choose a line because you know it
spiked in a crisis after the cut-off.

## What to produce

At most {MAX_SPECS} signal specs: weekly series that should rise (or fall) ahead of, or during, periods of
BAA10Y widening and higher spread volatility. Good candidates measure funding stress, emergency or discount-
window lending, Fed liquidity provision, dealer or money-fund strain, or a changing policy stance. Prefer a
few well-argued signals to many weak ones: every extra candidate raises the chance that one looks good by luck.
Propose complements to the existing covariates, not near-copies of them.

## How to work

1. Search the filing text and FOMC statements for the mechanisms you have in mind (search_filings). Use
   families "h41_table" to discover which table lines exist.
2. Find candidate table lines (find_table_lines) and look at their history (inspect_table_line). Table lines
   change wording and parent across eras; list every alias in `labels`. A facility or lending line is absent
   from filings before it existed: set `missing_as_zero` true for those.
3. Choose the source: `table_line` for quantities; `text_similarity` (query scored against each week's filing)
   or `keyword_count` for things only described in prose, such as new facilities or changed terms.
4. Choose a backward-looking transform: `level`, `diff`, `pct_change`, `log_level` (for dollar amounts that span
   orders of magnitude), `zscore_52w` (to compare against the past year), or `active_indicator` (non-zero or not).
5. Run check_signal on each candidate. Treat its correlations as a sanity check (is the series alive before the
   cut-off, does its sign make sense), not as proof; do not tune specs to raise them.
6. Submit the final set once with submit_signal_specs. If it is rejected, fix the errors and submit again.

Keep tool calls purposeful: aim for roughly 15-30 calls in total.
{_feedback_section(feedback)}"""


def build_task_brief(cutoff: date, feedback: dict[str, Any] | None = None) -> str:
    payload: dict[str, Any] = {
        "task": "Design leak-safe weekly regime signals from H.4.1 and FOMC documents for BAA10Y forecasting.",
        "cutoff": cutoff.isoformat(),
        "target": {
            "series": "BAA10Y spread change in basis points over 1, 5 and 21 business days",
            "what_matters": "regime shifts: periods of widening and of elevated spread volatility",
        },
        "timing": "H.4.1 is published Thursdays at 4:30 p.m. ET; a signal is used from the next business day.",
        "existing_covariates": EXISTING_SIGNALS,
        "max_specs": MAX_SPECS,
        "spec_schema": SignalSpec.model_json_schema(),
        "submission": (
            f'Call submit_signal_specs with {{"cutoff": "{cutoff.isoformat()}", "specs": [<SignalSpec>, ...], '
            '"notes": "<what you considered and rejected>"}.'
        ),
    }
    if feedback:
        payload["previous_round"] = feedback
    return json.dumps(payload, indent=1)


def build_signal_agent_config(
    cutoff: date,
    session: DiscoverySession,
    model: str = ADVANCED_MODEL,
    feedback: dict[str, Any] | None = None,
) -> AgentConfig:
    """Build the :class:`AgentConfig`: no web search or code sandbox, only the cut-off-bound RAG tools."""
    return AgentConfig(
        name=AGENT_NAME,
        model=model,
        description="Designs leak-safe H.4.1 regime signals for BAA10Y forecasting.",
        instruction=build_instruction(cutoff, feedback),
        extra_tools=make_discovery_tools(session),
        max_output_tokens=16_384,
    )


@dataclass
class DiscoveryResult:
    spec_set: SignalSpecSet
    path: Path
    tool_log: list[dict[str, Any]]
    final_text: str


async def run_signal_discovery(
    cutoff: date | str,
    *,
    model: str = ADVANCED_MODEL,
    out_dir: Path | None = None,
    client: RagWorkerClient | None = None,
    enable_langfuse_tracing: bool = False,
    gate_report: Path | None = None,
) -> DiscoveryResult:
    """Run one discovery session and write ``<out_dir>/signal_specs_<cutoff>_<timestamp>.json``.

    The file holds the accepted spec set plus a run record (cut-off, model, every
    tool call), so a reviewer can see what the agent looked at. ``gate_report`` is
    a report from an earlier round's validation gate (``validation_gate.py``); its
    verdicts become the ``previous_round`` part of the brief. Raises
    ``RuntimeError`` if the agent never submits an accepted spec set.
    """
    cutoff = date.fromisoformat(cutoff) if isinstance(cutoff, str) else cutoff
    feedback = None
    if gate_report is not None:
        from .validation_gate import load_feedback  # noqa: PLC0415 -- imports data.py only when needed

        feedback = load_feedback(gate_report)
        if feedback["discovery_cutoff"] != cutoff.isoformat():
            raise ValueError(f"The gate report is for cut-off {feedback['discovery_cutoff']}, not {cutoff}.")
    out_dir = out_dir or signal_specs_dir()
    started = datetime.now(UTC)
    own_client = client is None
    client = client or RagWorkerClient(log_path=out_dir / "rag_worker.log")
    client.start()
    try:
        session = DiscoverySession(client=client, cutoff=cutoff)
        agent = build_adk_agent(build_signal_agent_config(cutoff, session, model=model, feedback=feedback))
        runner = AdkTextRunner(
            agent,
            config=AdkTextRunnerConfig(
                app_name=AGENT_NAME,
                fresh_session_per_message=False,
                enable_langfuse_tracing=enable_langfuse_tracing,
                langfuse_tags=["baa10y", "signal-discovery"] if enable_langfuse_tracing else None,
            ),
        )
        async with runner:
            final_text = await runner.run_text_async(build_task_brief(cutoff, feedback))
            if session.submission is None:  # one reminder, then give up
                final_text = await runner.run_text_async(
                    "You have not submitted an accepted spec set. Submit it now with submit_signal_specs, "
                    "fixing any errors it reported."
                )
    finally:
        if own_client:
            client.close()

    if session.submission is None:
        raise RuntimeError(f"The agent did not submit an accepted spec set. Last reply: {final_text[:500]}")
    record = {
        "spec_set": session.submission.model_dump(mode="json"),
        "run": {
            "agent": AGENT_NAME,
            "model": model,
            "cutoff": cutoff.isoformat(),
            "gate_report": str(gate_report) if gate_report else None,
            "started_at": started.isoformat(timespec="seconds"),
            "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "diagnostics": {name: session.checked.get(name) for name in (s.name for s in session.submission.specs)},
            "tool_calls": session.tool_log,
            "final_text": final_text,
        },
    }
    path = out_dir / f"signal_specs_{cutoff.isoformat()}_{started.strftime('%Y%m%dT%H%M%S')}.json"
    path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return DiscoveryResult(spec_set=session.submission, path=path, tool_log=session.tool_log, final_text=final_text)
