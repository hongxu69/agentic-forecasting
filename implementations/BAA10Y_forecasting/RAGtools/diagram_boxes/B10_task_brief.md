# Box 10: Task brief

**In the diagram:** "target: BAA10Y change", "horizons 1 / 5 / 21 days", "pre-cut-off documents only".
**Feeds:** box 11 (Signal-discovery agent).
**Fed back by:** box 15, through the feedback arrow, in a second round.

## What it does

It sets up one discovery run: what to forecast, which signals already exist, the output format and
the cut-off date. The model receives this as two texts:

- the **instruction** (system prompt), which gives its role, the cut-off rules and how to work;
- the **task brief** (first user message), a JSON object.

## Code

| File | Status | Role |
|---|---|---|
| [`signal_agent/agent.py`](../../signal_agent/agent.py) | new | See the list below |

What `agent.py` provides for this box:

- [`build_instruction(cutoff, feedback=None)`](../../signal_agent/agent.py#L66) covers:
  - the role;
  - the cut-off rule ("work as if today were that date; do not use later history");
  - what to produce: at most `MAX_SPECS = 6` specs;
  - a six-step way of working;
  - a budget of about 15–30 tool calls.
- [`build_task_brief(cutoff, feedback=None)`](../../signal_agent/agent.py#L108) returns JSON with:
  - `task` and `cutoff`;
  - `target`: BAA10Y change in bp over 1, 5 and 21 business days, plus what matters (regime shifts);
  - `timing`: H.4.1 is out Thursdays at 4:30 p.m. ET and usable from the next business day;
  - `existing_covariates` (below);
  - `max_specs`, the full `SignalSpec` JSON schema and the submission format;
  - `previous_round`, only when feedback is passed.
- [`EXISTING_SIGNALS`](../../signal_agent/agent.py#L36) lists the covariates the stack already has, so the agent proposes complements and not near-copies.
- [`_feedback_section(feedback)`](../../signal_agent/agent.py#L47) adds a section to the instruction when a gate report is passed:
  - keep: resubmit unchanged;
  - revise: change the design and give it a new name;
  - drop: do not resubmit.

  It also warns that the verdicts come from data after the cut-off.

## Inputs and outputs

- **Input:** the cut-off date and, optionally, a gate report from box 15 (`gate_<cutoff>_<ts>.json`), loaded with `validation_gate.load_feedback`.
- **Output:** two strings, passed to the agent in box 11.

## Leak safety

The brief contains nothing from after the cut-off, except the gate verdicts in a second round.
The protocol for that case is in [`../../signalDiscoveryAgentDesc.md`](../../signalDiscoveryAgentDesc.md):
judge round 2 on a later window that neither round saw.
