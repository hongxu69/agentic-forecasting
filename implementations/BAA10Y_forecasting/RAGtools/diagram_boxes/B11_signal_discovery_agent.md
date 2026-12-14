# Box 11: Signal-discovery agent (LLM)

**In the diagram:** "Asks: which disclosures carry a credit-regime signal, and how should each become a weekly
series?", "Tools: search, table lines, check, submit (cut-off bound)", "Output: up to 6 signal specs".
**Fed by:**

- box 10 (Task brief);
- box 9, "hybrid search";
- box 5, "table lookup";
- box 15, "feedback".

**Feeds:**

- box 12, "table-line specs";
- box 13, "text specs".

## What it does

An LLM agent (Google ADK, `ADVANCED_MODEL`) designs **signal specs**: weekly series that should
rise or fall ahead of BAA10Y widening and higher spread volatility. It **never produces numbers**.
A spec says:

- where the information lives: a table line, or a text query scored against each week's filing;
- how to transform it, backward-looking only;
- the sign it should have;
- the evidence it found before the cut-off.

Code turns specs into series (boxes 12 and 13).

All five tools are bound to the cut-off. The model cannot ask for anything published later.

## Code

The agent runs in the **repo-root** environment (ADK, `aieng`). The stores and the E5 model live in the
**BAA10Y** environment. A small JSON-lines worker connects the two.

| File | Env | Status | Role |
|---|---|---|---|
| [`signal_agent/agent.py`](../../signal_agent/agent.py) | root | new | [`build_signal_agent_config`](../../signal_agent/agent.py#L130) gives the `AgentConfig`: no web search, no code sandbox, only the RAG tools. [`run_signal_discovery(cutoff, model, out_dir, client, gate_report)`](../../signal_agent/agent.py#L155) runs one session and writes the run record |
| [`signal_agent/tools.py`](../../signal_agent/tools.py) | root | new | [`make_discovery_tools(session)`](../../signal_agent/tools.py#L52) returns the five tools: `search_filings`, `find_table_lines`, `inspect_table_line`, `check_signal`, `submit_signal_specs`. [`DiscoverySession`](../../signal_agent/tools.py#L27) holds the cut-off, the call log, the diagnostics and the accepted submission |
| [`signal_agent/rag_client.py`](../../signal_agent/rag_client.py) | root | new | [`RagWorkerClient`](../../signal_agent/rag_client.py#L40) starts the worker with the BAA10Y interpreter (override with `BAA10Y_RAG_PYTHON`) and sends one request per tool call under a lock |
| [`rag/tool_server.py`](../../src/baa10y_forecasting/rag/tool_server.py) | BAA10Y | new | [`ToolService`](../../src/baa10y_forecasting/rag/tool_server.py#L41), the worker side. Its ops: `ping`, `search` (box 9), `find_lines` and `line_summary` (box 5), `check_spec` (`SignalBuilder.diagnose`, box 12) |
| [`rag/signal_specs.py`](../../src/baa10y_forecasting/rag/signal_specs.py) | both | new | The contract, in Pydantic only, so both environments import it. See the list below |
| [`signal_agent/__init__.py`](../../signal_agent/__init__.py) | root | new | Public exports |

What `signal_specs.py` defines:

- [`SignalSpec`](../../src/baa10y_forecasting/rag/signal_specs.py): `name`, `description`, `hypothesis`, `regime_link`, `expected_sign`, `source`, `transform`, `units` and `evidence`.
- Three sources: `TableLineSource`, `TextSimilaritySource` and `KeywordCountSource`.
- `SignalSpecSet`, which:
  - allows at most 6 specs;
  - requires unique names;
  - **rejects any evidence dated after the cut-off**.

The tools and where each one is answered:

| Tool | Worker op | Answered by |
|---|---|---|
| `search_filings(query, families, k)` | `search` | Box 9 |
| `find_table_lines(words, table_key)` | `find_lines` | Box 5, `find_lines` |
| `inspect_table_line(table_key, labels, path, column, table_title)` | `line_summary` | Box 5, `series` |
| `check_signal(spec_json)` | `check_spec` | `SignalBuilder.diagnose` (in-sample screen up to the cut-off) |
| `submit_signal_specs(specs_json)` | `check_spec`, for any spec not yet checked | Validates the schema, the cut-off and that each spec has data before the cut-off |

## Inputs and outputs

- **Reads:**
  - the vector index (boxes 7 and 8) and the table store (box 5), through the worker;
  - optionally, a gate report (box 15).
- **Writes:** `data/h41_rag/signal_specs/signal_specs_<cutoff>_<timestamp>.json`. It holds the accepted spec set plus a run record: model, cut-off, the gate report used, per-spec diagnostics, every tool call and the final text.

## Run it

You need the Vector proxy credentials (`OPENAI_BASE_URL`, `OPENAI_API_KEY`). Run in the repo-root
environment, from `implementations/BAA10Y_forecasting/`:

```python
import asyncio
from signal_agent import run_signal_discovery

result = asyncio.run(run_signal_discovery("2010-12-31"))                         # round 1
result = asyncio.run(run_signal_discovery("2010-12-31", gate_report=gate_json))  # round 2, with gate feedback
```

## Tests

- [`tests/test_signal_builder.py`](../../tests/test_signal_builder.py): `test_spec_set_rejects_late_evidence_and_duplicate_names`.
- The agent itself has not had a live run yet.

## More detail

- [`../../signalDiscoveryAgentDesc.md`](../../signalDiscoveryAgentDesc.md): design, leak-safety argument and protocol.
