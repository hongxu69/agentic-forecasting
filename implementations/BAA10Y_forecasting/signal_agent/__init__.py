"""BAA10Y signal-discovery agent (see ``signalDiscoveryAgentDesc.md``).

Runs in the repo-root environment. It imports the spec schema from the BAA10Y
RAG package (``src/baa10y_forecasting``), which is pure Pydantic, so that
package's ``src`` directory is put on ``sys.path`` here; the heavy RAG
dependencies stay in the worker process (``rag_client.py``).
"""

from __future__ import annotations

import sys
from pathlib import Path


_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from .agent import (  # noqa: E402
    AGENT_NAME,
    DiscoveryResult,
    build_instruction,
    build_signal_agent_config,
    build_task_brief,
    run_signal_discovery,
)
from .rag_client import RagWorkerClient, RagWorkerError  # noqa: E402
from .tools import DiscoverySession, make_discovery_tools  # noqa: E402
from .validation_gate import GateConfig, decide_verdict, feedback_for_agent, load_feedback, run_gate  # noqa: E402


__all__ = [
    "AGENT_NAME",
    "DiscoveryResult",
    "DiscoverySession",
    "GateConfig",
    "RagWorkerClient",
    "RagWorkerError",
    "build_instruction",
    "build_signal_agent_config",
    "build_task_brief",
    "decide_verdict",
    "feedback_for_agent",
    "load_feedback",
    "make_discovery_tools",
    "run_gate",
    "run_signal_discovery",
]
