"""Signal specs: the contract between the signal-discovery agent and the series builder.

The agent never produces numbers. It produces a :class:`SignalSpecSet`: for each
candidate regime signal, *where* the information lives in the H.4.1 corpus (a
table line, or a text query scored against each week's filing), *how* to turn it
into a weekly series (a causal transform), what sign it should have, and the
evidence it found before the discovery cut-off. ``signal_builder.py`` turns a
spec into numbers deterministically, so the same spec always gives the same
series and every weekly value uses only that week's filing and earlier ones.

This module depends on Pydantic only, so both the agent (repo-root environment)
and the builder (this package's environment) import it.
"""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


MAX_SPECS = 6  # every extra candidate raises the odds that one looks good by luck

Transform = Literal["level", "diff", "pct_change", "log_level", "zscore_52w", "active_indicator"]
RegimeLink = Literal["credit_stress", "funding_stress", "liquidity_provision", "policy_stance", "other"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TableLineSource(_Strict):
    """A line of an H.4.1 table, read from the table store."""

    kind: Literal["table_line"] = "table_line"
    table_key: str = Field(description="Table name from find_table_lines, e.g. 'factors_affecting_reserves'.")
    labels: list[str] = Field(
        min_length=1, description="Every wording of the row label across eras (aliases); matched after normalization."
    )
    path: str = Field(
        default="", description="Full 'Parent > Child' path; only needed when a label is ambiguous within a filing."
    )
    column: str = Field(default="", description="Column name (e.g. 'week_avg', 'wednesday'); empty = primary column.")
    table_title: str = Field(default="", description="Fragment of the table title; needed for facility_llc tables.")
    missing_as_zero: bool = Field(
        default=False,
        description="Treat weeks where the line is not printed as 0. Right for facilities (absent = no lending).",
    )


class TextSimilaritySource(_Strict):
    """How closely each week's filing text matches a query (E5 cosine similarity)."""

    kind: Literal["text_similarity"] = "text_similarity"
    query: str = Field(min_length=8, description="What the text should be about, in plain words.")
    aggregation: Literal["max", "mean_top3"] = Field(
        default="max", description="Per filing: best-matching chunk, or mean of the three best."
    )


class KeywordCountSource(_Strict):
    """How many of each week's filing chunks mention any of the keywords."""

    kind: Literal["keyword_count"] = "keyword_count"
    keywords: list[str] = Field(min_length=1, description="Case-insensitive phrases; a chunk counts once.")


SignalSource = Annotated[TableLineSource | TextSimilaritySource | KeywordCountSource, Field(discriminator="kind")]


class Evidence(_Strict):
    """A passage or table line the agent saw, published before the discovery cut-off."""

    source_file: str
    file_date: int = Field(description="YYYYMMDDHHMM publication time, as returned by the tools.")
    excerpt: str = Field(max_length=400)


class SignalSpec(_Strict):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{2,40}$", description="snake_case id, becomes signal_<name>_l1b.")
    description: str = Field(min_length=10, max_length=300)
    hypothesis: str = Field(
        min_length=20, description="Why this should lead credit-regime shifts in BAA10Y (the mechanism)."
    )
    regime_link: RegimeLink
    expected_sign: Literal[1, -1] = Field(
        description="+1: a higher signal value should come with BAA10Y widening / higher spread volatility."
    )
    source: SignalSource
    transform: Transform = "level"
    units: str = "see description"
    evidence: list[Evidence] = Field(min_length=1, max_length=5)


class SignalSpecSet(_Strict):
    cutoff: date = Field(description="Discovery cut-off: no evidence or data after this date was used.")
    specs: list[SignalSpec] = Field(min_length=1, max_length=MAX_SPECS)
    notes: str = ""

    @field_validator("specs")
    @classmethod
    def _unique_names(cls, specs: list[SignalSpec]) -> list[SignalSpec]:
        names = [s.name for s in specs]
        if len(names) != len(set(names)):
            raise ValueError(f"spec names must be unique: {names}")
        return specs

    @model_validator(mode="after")
    def _evidence_before_cutoff(self) -> SignalSpecSet:
        limit = int(self.cutoff.strftime("%Y%m%d") + "2359")
        late = [(s.name, e.source_file) for s in self.specs for e in s.evidence if e.file_date > limit]
        if late:
            raise ValueError(f"evidence published after the cut-off {self.cutoff}: {late}")
        return self


def series_id_for(spec_name: str) -> str:
    """Return the data-service series id of a built signal (lagged one business day, like other H.4.1 series)."""
    return f"signal_{spec_name}_l1b"
