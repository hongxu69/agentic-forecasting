# Proposal: Agentic RAG for Regime-Relevant Unstructured Data (energy_oil_forecasting)

**Status:** Draft — for review
**Author:** [fill in]
**Scope:** `implementations/energy_oil_forecasting/` (`analyst_agent`, `adaptive_agent`)
**Related:** [`vector-llm-proxy.md`](vector-llm-proxy.md), [`adaptive-agent-notebook-design.md`](adaptive-agent-notebook-design.md)

---

## 1. Motivation (TL;DR)

Our WTI forecasting agents currently pull unstructured market context (OPEC+ decisions, geopolitical risk, inventory releases) exclusively through live Google Search grounding. This works, but it has real, documented limitations for a project whose core value proposition is **reproducible, auditable backtesting** — see §3. This doc proposes adding an **agentic RAG** path over a curated corpus of primary-source PDFs (EIA, IEA, OPEC reports, etc.) as a complementary retrieval tool, and lays out a scoped feasibility demo to validate it before any larger investment.

**Ask:** review the comparison in §4 and the effort estimate in §6, and green-light the feasibility demo (~2–2.5 engineer-weeks).

---

## 2. How the current system handles unstructured data

Two agents in this reference implementation use unstructured (news/text) context: `analyst_agent` (news-grounded and code-exec configs) and `adaptive_agent` (the persistent, learning analyst). Both use the same mechanism.

### 2.1 The mechanism: `search_web`, a live Google Search tool

`ContextRetrievalConfig` ([`agent_factory.py`](../aieng-forecasting/aieng/forecasting/methods/agentic/agent_factory.py)) attaches a `search_web` function tool to the agent. Under the hood it calls Gemini's server-side `googleSearch` grounding extension through our internal Vector proxy, and layers a **temporal-leakage verifier** on top: a second, independent LLM call inspects the search result and strips any claim whose *content* could only be known on/after the forecast's `as_of` cutoff, retrying up to `verifier_max_attempts` times before giving up and returning a `[SEARCH_VERIFICATION_FAILED]` sentinel.

### 2.2 Regime detection is a separate, purely quantitative step

Volatility-regime classification (the `vol-regime` skill used by `adaptive_agent`, and `statistical-analysis` used by `analyst_agent`'s code-exec config) runs entirely inside an E2B sandbox on **price history only** — rolling annualized volatility → low/normal/elevated/extreme, plus a z-score anomaly check. No news or text input touches this calculation.

### 2.3 Fusion happens only in the LLM's head, not in code

News and the regime label are never combined by a deterministic function. Both land as separate tool-result messages in the same conversation; the top-level analyst LLM is instructed, in prose, to read both and apply judgment. The adaptive agent's mutable strategy (`wti-strategy` skill, backed by `WtiStrategyState`) stores this as literal condition/adjustment text pairs (e.g. *"vol regime is elevated or extreme" → "widen 80% CI by 12%"*), rendered into a markdown table the LLM re-reads and pattern-matches against every time. Nothing enforces that match programmatically — it's LLM interpretation, every single forecast.

---

## 3. Limitations of the current approach

| # | Limitation | Why it matters here |
|---|---|---|
| 1 | **Soft temporal cutoff.** Enforcement relies on a prompt instruction plus an LLM verifier judging recency from claim substance — not a hard guarantee. Verifier failures fall back to no context at all. | Backtests are only trustworthy if no post-cutoff information leaks in. This is the single biggest integrity risk for our published backtest numbers. |
| 2 | **No defense against misinformation or conflicting sources.** The verifier checks *recency only* — it has zero mechanism for judging factual accuracy, source credibility, or resolving contradictory reports. | An agent basing a forecast on SEO spam or a fabricated claim has no structural safeguard today. |
| 3 | **Unpredictable, hard-to-bound cost.** The verifier can trigger up to `verifier_max_attempts` full search-then-verify round trips per query. Google's server-side grounding retrieval (how many pages it reads before synthesizing) is entirely opaque and not configurable from our code — we can't bound it, and we don't have visibility into whether/how it's billed separately through the Vector proxy. | Cost and latency per forecast are not knowable in advance, which is awkward for both budgeting and controlled experiments. |
| 4 | **Non-reproducible across reruns.** Google's live index and ranking drift over time, so re-running the *same historical `as_of`* later can return different search results and thus a different forecast. | Directly undermines the adaptive agent's evidence-governance design (`record_observation`, `graduate_hypothesis`) — findings are supposed to be auditable, but the underlying evidence isn't stable. |
| 5 | **Regime detection is reactive, not anticipatory.** Because regime classification only reads price history, a genuine regime-changing signal that hasn't yet moved the price (e.g. a fresh OPEC+ statement) can't influence the regime label itself — only the loosely-coupled narrative layer, at the LLM's discretion. | We may be missing a whole class of leading indicators the current architecture can't structurally use. |

---

## 4. Proposal: Agentic RAG over a curated PDF corpus

**"Agentic"** here means the same pattern we already use for `search_web`: a `rag_search` tool the LLM calls on demand, possibly multiple times with refined queries, deciding for itself when it has enough evidence — not a single fixed retrieval bolted on before the prompt. This is a drop-in sibling to `ContextRetrievalConfig`, not a new orchestration paradigm, which is good news for feasibility (see §6).

### 4.1 Comparison

| | **Current: Google Search (`search_web`)** | **Proposed: Agentic RAG (curated PDFs)** |
|---|---|---|
| **Temporal cutoff (backtesting)** | Soft — prompt instruction + LLM verifier, retries, can still leak | **Hard & deterministic** — filter the index by document metadata (`publish_date < as_of`) before retrieval even runs. No verifier needed for this project's backtests. |
| **Reproducibility** | Low — live index/ranking drift; not exactly repeatable | **High** — same corpus + same query + same embeddings = same result, every time |
| **Cost / token predictability** | Variable — retry loop, opaque server-side retrieval, unclear billing pass-through | **Bounded** — fixed top-k × chunk size, one retrieval pass, no hidden retries |
| **Resistance to fake/low-quality content** | None beyond recency checking — no fact or source-credibility filter | Strong, **if curation is disciplined** — a vetted source list (EIA, IEA, OPEC MOMR) structurally excludes spam and fabricated content |
| **Coverage / recall** | Effectively unlimited — the whole indexed web | **Bounded by what's ingested** — silent gaps if a report was never downloaded |
| **Freshness (live/production use)** | Strong — this is its purpose | Weak unless the corpus has a continuous refresh pipeline |
| **Auditability** | Source URLs only, uneven quality of provenance | **Page/chunk-level citation** from known documents — matches our evidence-governance philosophy directly |
| **Failure mode** | Explicit sentinel on verification failure | Silent under-coverage unless we add our own "not enough evidence" check |

### 4.2 Caveats to carry forward honestly

- Curation quality does all the work for point 4 above — a RAG corpus built from low-quality PDFs has the same fake-news exposure as search. This is a discipline requirement, not something the RAG architecture guarantees for free.
- RAG doesn't automatically resolve legitimate source disagreement over time (e.g., a revised EIA estimate, or two reputable sources holding different views) — see §4.3 for how we propose to handle this rather than treating it as a blocker.
- RAG is not a full replacement for live freshness. **Recommendation: hybrid, not swap** — RAG as the default for backtesting/protected evaluation (where reproducibility and clean cutoffs are the whole point), Search retained for live forecasting where breaking news matters.

### 4.3 Reconciling conflicting sources

A curated corpus does not eliminate disagreement — e.g., a long-term outlook published in January projecting higher yields vs. a mid-year report projecting a drop, or two reputable sources simply holding different views. We propose a layered, mostly-deterministic approach rather than leaving reconciliation to ad hoc LLM judgment in-context (the same informal-fusion failure mode flagged in §2.3 for regime + news):

1. **Same-series supersession (deterministic, code-level).** When two documents are from the same publisher's series and cover the same forecast period (e.g., EIA's January STEO vs. its July STEO), the later `publish_date` wins automatically. This is not conflict resolution so much as "use the freshest data" — no LLM judgment required.
2. **Source-tier weighting.** For genuinely different sources, assign each ingested document a coarse credibility tier at curation time (Tier 1: primary agencies — EIA/IEA/OPEC; Tier 2: major sell-side research and wire services; Tier 3: secondary commentary). A composite score of `tier weight × recency decay` picks a primary view without needing a fine-grained ranked list per predictive factor, which would be real over-engineering for a first version.
3. **Structured claim extraction before reconciliation.** At ingestion, run a lightweight extraction pass per document into structured claims — `(source, publish_date, forecast_target, horizon, direction, magnitude)` — and apply the supersession/tier rule in code. Only the resolved conclusion, the minority view, and why it was deprioritized get passed into the forecasting agent's context, rather than raw conflicting paragraphs.
4. **Disagreement as a signal, not noise to suppress.** When reputable, non-superseding sources genuinely disagree, don't force a winner — flag it (e.g., "3 of 4 Tier-1 sources project higher demand; 1 diverges") and feed that into the same calibration-correction mechanism the adaptive agent already uses for volatility regimes: elevated cross-source disagreement widens the prediction interval, with the disagreement itself recorded as an auditable reason. This also preserves outlier signals that may turn out to be early leading indicators rather than discarding them.

This keeps the reconciliation logic auditable and testable, consistent with the project's evidence-governance philosophy, and avoids asking the LLM to silently blend numbers from conflicting sources.

---

## 5. What needs to be added or updated

This mirrors the existing `ContextRetrievalConfig` / `search_web` pattern so it slots into `AgentConfig` with minimal structural change.

1. **Corpus curation** — select and download a small, dated set of primary-source PDFs (EIA Short-Term Energy Outlook, EIA Weekly Petroleum Status Report, IEA Oil Market Report, OPEC MOMR) spanning the existing 2025 backtest window, tagged with `publisher`, `series`, `publish_date`, and a coarse credibility `tier` (1–3, per §4.3).
2. **Ingestion pipeline** — PDF text extraction, chunking, embedding, and a vector index, plus a lightweight structured-claim extraction pass (`source`, `publish_date`, `forecast_target`, `horizon`, `direction`, `magnitude`) used by the reconciliation logic below. *(Open question, see §7: does the Vector proxy expose an embeddings endpoint, or do we need a separate provider/local model? Nothing in `aieng-forecasting` currently does embeddings — this is net-new infrastructure.)*
3. **`RagRetrievalConfig` + `rag_search` tool** in `agent_factory.py`, mirroring `ContextRetrievalConfig`'s shape — filtering candidate chunks by `as_of` metadata *before* retrieval (structural temporal fence), applying same-series supersession automatically, and computing a tier × recency score plus a disagreement flag across surviving claims (§4.3) before anything reaches the agent's context.
4. **Wire into `adaptive_agent` / `analyst_agent`** — add `rag_search` as an available tool/skill alongside (not yet instead of) `search_web`; update the system instruction to describe when to prefer each, and to treat a disagreement flag as a calibration input (widen intervals) rather than something to silently resolve.
5. **Comparison notebook** — reuse the existing `04_systematic_backtest_eval.ipynb` pattern to run the same 2025 backtest origins through a Search-grounded agent and a RAG-grounded agent side by side, capturing CRPS/MAE/Brier, token/cost counters, and a manual spot-check for leakage, hallucination, and disagreement-handling behavior.
6. **Evidence-governance touch-up** — extend the existing mutation tools (`record_observation`, etc.) so an observation can cite a RAG chunk ID or a recorded disagreement flag, not just free text, improving auditability of the strategy state itself.

---

## 6. Effort estimate — feasibility demo scope

Scoped as a **proof of concept**, not production infra: small curated corpus (~30–50 documents), one new tool, one comparison notebook.

| Task | Estimate |
|---|---|
| Corpus curation & metadata scaffolding (source selection, download, publisher/series/date/tier tagging) | 2–3 days |
| Ingestion pipeline (extraction, chunking, embeddings, vector index) | 2–3 days |
| Reconciliation logic (same-series supersession, tier × recency scoring, disagreement flag) | 1–2 days |
| `RagRetrievalConfig` + `rag_search` tool, with `as_of` metadata filtering and reconciliation wired in | 2 days |
| Wire into `adaptive_agent`/`analyst_agent`, update instructions | 1 day |
| Comparison notebook (Search vs. RAG vs. hybrid on the 2025 backtest) | 3–4 days |
| Write-up and team demo | 1 day |
| **Total** | **~2.5–3 engineer-weeks** |

This buys a concrete, numbers-backed answer to "does RAG actually improve reproducibility/quality/cost here" before we decide whether to invest further (continuous corpus refresh, broader source coverage, production hardening).

---

## 7. Open questions / risks

- **Embeddings provider**: does the Vector proxy support an embeddings endpoint, or do we need a separate key/provider (or a local embedding model) for this POC?
- **Corpus maintenance ownership**: who keeps the PDF corpus current after the demo, and on what cadence?
- **Licensing**: confirm redistribution/internal-use terms for the chosen primary sources (EIA/IEA/OPEC documents are generally public, but worth a one-line confirmation).
- **Tier-list ownership**: §4.3 proposes a coarse 3-tier credibility ranking for sources — who assigns and maintains it as new source types get added, and does it need sign-off beyond the immediate team?
