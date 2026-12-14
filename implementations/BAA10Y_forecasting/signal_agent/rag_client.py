"""Client for the RAG tool worker (``src/baa10y_forecasting/rag/tool_server.py``).

The agent runs in the repo-root environment; the vector index, table store and
E5 model need the BAA10Y package's own environment
(``implementations/BAA10Y_forecasting/.venv``). :class:`RagWorkerClient` starts
the worker with that interpreter once and sends it one JSON request per tool
call. Calls are serialized with a lock, because ADK may run tool calls in
parallel and the worker answers one request at a time.

Override the interpreter with the ``BAA10Y_RAG_PYTHON`` environment variable.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any


_PACKAGE_DIR = Path(__file__).resolve().parents[1]
WORKER_SCRIPT = _PACKAGE_DIR / "src" / "baa10y_forecasting" / "rag" / "tool_server.py"


class RagWorkerError(RuntimeError):
    """The worker reported an error for one request (the worker itself keeps running)."""


def default_worker_python() -> Path:
    override = os.environ.get("BAA10Y_RAG_PYTHON")
    if override:
        return Path(override)
    venv = _PACKAGE_DIR / ".venv"
    return venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


class RagWorkerClient:
    def __init__(self, python: Path | None = None, log_path: Path | None = None) -> None:
        self.python = Path(python) if python else default_worker_python()
        if not self.python.exists():
            raise FileNotFoundError(
                f"RAG worker interpreter not found: {self.python}. Create the BAA10Y venv "
                "(see RAGtools/running_the_pipeline.md) or set BAA10Y_RAG_PYTHON."
            )
        self.log_path = log_path
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._log: Any = None

    def start(self) -> RagWorkerClient:
        if self._proc is None:
            self._log = open(self.log_path, "a", encoding="utf-8") if self.log_path else subprocess.DEVNULL  # noqa: SIM115
            self._proc = subprocess.Popen(
                [str(self.python), "-u", str(WORKER_SCRIPT)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._log,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
            self.call("ping")
        return self

    def call(self, op: str, **args: Any) -> Any:
        if self._proc is None:
            self.start()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        with self._lock:
            self._proc.stdin.write(json.dumps({"op": op, "args": args}) + "\n")
            self._proc.stdin.flush()
            line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError(f"RAG worker exited (code {self._proc.poll()}); see {self.log_path or 'its stderr'}")
        response = json.loads(line)
        if not response.get("ok"):
            raise RagWorkerError(response.get("error", "unknown worker error"))
        return response["result"]

    def close(self) -> None:
        if self._proc is not None:
            if self._proc.stdin:
                self._proc.stdin.close()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None
        if self._log not in (None, subprocess.DEVNULL):
            self._log.close()
        self._log = None

    def __enter__(self) -> RagWorkerClient:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.close()
