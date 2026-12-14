"""Parse every numeric line of every table in an H.4.1 filing into a structured row.

``structured_extraction.py`` reads three numbers out of Table 1. This module keeps
*all* table lines, so new signals can be built from any line item without
re-reading the PDFs. One :class:`TableLine` per printed row carries:

* ``table_key`` -- a stable name for the table (``factors_affecting_reserves``,
  ``consolidated_condition``, ...). Table *numbers* change across eras (the
  consolidated statement is table 2 in 2005 and table 5 in 2025), titles do not.
* ``label`` and ``path`` -- the row label, with wrapped lines rejoined and footnote
  markers removed, and its parent rows recovered from indentation
  (``Deposits > U.S. Treasury, General Account``).
* ``values`` and ``columns`` -- every number on the row, named where the table's
  layout is known (``week_avg``, ``chg_prev_week``, ``chg_year_ago``,
  ``wednesday``; ``total`` plus the twelve Reserve Banks; maturity buckets).
* ``parse_ok`` -- ``False`` when the numbers cannot be trusted. Before about 2009
  the per-Reserve-Bank tables print digits with stray spaces ("11,04 8 53 5"),
  which cannot be split into columns reliably; those rows keep their label (so the
  line can still be discovered) but carry no values.

Tables are found by content: a title line followed by "Millions of dollars". A
table's rows end at its footnotes or note line. Column-header lines (dates,
"Week ended", "Wednesday") are dropped.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path


# ---------------------------------------------------------------------------
# Tables and their columns
# ---------------------------------------------------------------------------

# Checked in order; the first fragment found in the lower-cased title wins.
_TABLE_KEYS: tuple[tuple[str, str], ...] = (
    ("memorandum item", "memorandum_items"),
    ("maturity distribution", "maturity_distribution"),
    ("each federal reserve bank", "condition_by_bank"),
    ("consolidated statement of condition", "consolidated_condition"),
    ("collateral held against", "fr_notes_collateral"),
    ("agents' accounts", "fr_notes_collateral"),
    ("mortgage-backed securities", "mbs_supplement"),
    ("factors affecting reserve balances", "factors_affecting_reserves"),
    ("llc", "facility_llc"),
    ("funding facility", "facility_llc"),  # an LLC table whose title wrapped before "LLC"
)

TABLE_NAMES: dict[str, str] = {
    "factors_affecting_reserves": "Factors Affecting Reserve Balances",
    "memorandum_items": "Memorandum Items",
    "maturity_distribution": "Maturity Distribution",
    "consolidated_condition": "Consolidated Statement of Condition of All Federal Reserve Banks",
    "condition_by_bank": "Statement of Condition of Each Federal Reserve Bank",
    "fr_notes_collateral": "Collateral Held against Federal Reserve Notes",
    "mbs_supplement": "Supplemental Information on Mortgage-Backed Securities",
    "facility_llc": "Information on Principal Accounts of a Facility LLC",
    "other": "Other table",
}

RESERVE_BANKS: tuple[str, ...] = (
    "boston",
    "new_york",
    "philadelphia",
    "cleveland",
    "richmond",
    "atlanta",
    "chicago",
    "st_louis",
    "minneapolis",
    "kansas_city",
    "dallas",
    "san_francisco",
)
_WEEKLY_COLUMNS = ("week_avg", "chg_prev_week", "chg_year_ago", "wednesday")
_CONDITION_COLUMNS = ("wednesday", "chg_prev_week", "chg_year_ago")
_MATURITY_COLUMNS = (
    "within_15_days",
    "days_16_to_90",
    "days_91_to_1y",
    "over_1y_to_5y",
    "over_5y_to_10y",
    "over_10y",
    "all",
)


def table_key_for(title: str) -> str:
    lower = title.lower()
    for fragment, key in _TABLE_KEYS:
        if fragment in lower:
            return key
    return "other"


def columns_for(table_key: str, n_values: int) -> list[str]:
    """Name the columns where the layout is known for this table and value count; otherwise ``col_0`` ..."""
    known: dict[tuple[str, int], Sequence[str]] = {
        ("factors_affecting_reserves", 4): _WEEKLY_COLUMNS,
        ("memorandum_items", 4): _WEEKLY_COLUMNS,
        ("consolidated_condition", 3): _CONDITION_COLUMNS,
        ("condition_by_bank", 13): ("total", *RESERVE_BANKS),
        ("maturity_distribution", 7): _MATURITY_COLUMNS,
    }
    if (table_key, n_values) in known:
        return list(known[(table_key, n_values)])
    if n_values == 1:
        return ["value"]
    return [f"col_{i}" for i in range(n_values)]


def primary_column(columns: Sequence[str]) -> str | None:
    """Return the column a plain lookup uses: the row total for maturity tables, otherwise the first column."""
    if not columns:
        return None
    return "all" if "all" in columns else columns[0]


# ---------------------------------------------------------------------------
# One printed line -> label + numbers
# ---------------------------------------------------------------------------

_NUM_TOKEN = re.compile(r"^[+\-]?\d(?:[\d,]*\d)?(?:\.\d+)?$")  # never ends in "," ("Sep 11," is a date)
_WELL_FORMED_NUMBER = re.compile(r"^[+\-]?\d{1,3}(?:,\d{3})*(?:\.\d+)?$")
_NA_TOKEN = re.compile(r"^(?:\.\.\.|…|[^\w\s+\-()*]+)$")  # "...", "…", or mojibake for them
_FOOTNOTE_TAIL = re.compile(r"(?:(?<=[A-Za-z.)])\d{1,2}(?:,\d{1,2})*|\s*\(\d[\d,]*\))\s*$")
_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?"
_DATE_ENDING = re.compile(_MONTH + r"\s+\d{1,2},?$", re.IGNORECASE)
_HEADER_WORDS = re.compile(
    r"\b(?:week ended|wednesday|change from|change since|averages of daily)\b",
    re.IGNORECASE,
)


def _normalize_numeric_text(text: str) -> str:
    # A standalone run (2+) of dashes or replacement chars is the 2000-era "not applicable" marker; a single one is a dash.
    s = re.sub(r"(?<!\S)[\u2013\u2014\ufffd]{2,}(?!\S)", "...", text)
    s = s.replace("\ufffd", "-").replace("\u2013", "-").replace("\u2014", "-")
    s = re.sub(r"\.\s\.\s\.", "...", s)
    s = re.sub(r"\(\s*([\d,\s]+?)\s*\)", lambda m: "(" + m.group(1).replace(" ", "") + ")", s)
    s = re.sub(r"(\d) ,(\d{3})", r"\1,\2", s)  # "860 ,588"
    s = re.sub(r"(\d)([+\-])(?=\s|$)", r"\1 \2", s)  # "0- 140- 163,788+" (sign printed after a number)
    return re.sub(r"(?<![\w)])([+\-])\s+(?=\d)", r"\1", s)  # "+ 69,648" -> "+69,648"


def split_label_values(text: str) -> tuple[str, list[str]]:
    """Split a printed row into its label and the trailing run of number tokens (as printed)."""
    tokens = _normalize_numeric_text(text).split()
    j = len(tokens)
    while j > 0 and (_NUM_TOKEN.match(tokens[j - 1]) or _NA_TOKEN.match(tokens[j - 1])):
        j -= 1
    # A lone trailing "(" or other symbol is never a value; keep the label intact.
    return " ".join(tokens[:j]), tokens[j:]


def parse_values(tokens: Sequence[str]) -> tuple[list[float | None], bool]:
    """Convert number tokens to floats (``None`` for "not applicable"); ``ok`` is False if any is malformed."""
    values: list[float | None] = []
    ok = True
    for tok in tokens:
        if _NA_TOKEN.match(tok):
            values.append(None)
            continue
        if not _WELL_FORMED_NUMBER.match(tok):
            ok = False
        try:
            values.append(float(tok.replace(",", "")))
        except ValueError:
            values.append(None)
            ok = False
    return values, ok


def clean_label(label: str) -> str:
    """Drop footnote markers ("Bills2", "Banks (6)", "pledged1,2"), estimate stars and trailing colons."""
    out = label.replace("�", "-").strip()
    for _ in range(2):
        out = _FOOTNOTE_TAIL.sub("", out).rstrip(" *:")
    return re.sub(r"\s+", " ", out).strip()


def normalize_label(label: str) -> str:
    """Lower-case, unify dashes, drop commas: tolerant of punctuation drift across eras."""
    text = re.sub(r"[‐-―\-]", "-", label.lower())
    text = re.sub(r"\s*-\s*", "-", text.replace(",", ""))
    return re.sub(r"\s+", " ", text).strip()


def is_header_row(label: str) -> bool:
    """Column-header rows end in a date ("Sep 10, 2025") or use header wording ("Week ended")."""
    return bool(_DATE_ENDING.search(label) or _HEADER_WORDS.search(label) or "$" in label)


# ---------------------------------------------------------------------------
# Page structure: titles, footnotes, wrapped labels, hierarchy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RawLine:
    text: str
    x0: float


@dataclass
class TableLine:
    table_number: str | None
    table_key: str
    table_title: str
    page: int
    line_no: int
    label: str
    label_norm: str
    parent: str | None
    path: str
    indent: float
    columns: list[str]
    values: list[float | None]
    parse_ok: bool
    raw: str


_TABLE_NUMBER = re.compile(r"^(\d{1,2}[A-Z]?)\.\s+")
_TITLE_TRAILERS = re.compile(
    r"(?:\s*\(continued\)|,\s*continued|,?\s+(?:on\s+)?" + _MONTH + r"\s+\d{1,2},\s*\d{4})+\s*$", re.IGNORECASE
)
_REGION_END = re.compile(
    r"^(?:\d{1,2}\.?\s*[A-Z(]|\d{1,2}\.\S|Notes?:|Note on consolidation|Components may not|\*\s*Estimated"
    r"|Sources?:|\.\.\.\s*Not applicable|On [A-Z][a-z]+ \d)"
)
_CONNECTOR_END = re.compile(r"(?:,|\(|-|&|\b(?:of|and|the|to|for|by|in|on|with|from|or|at|than))$", re.IGNORECASE)
_SECTION_WORDS = frozenset({"assets", "liabilities", "capital", "capital accounts", "memo", "memo:"})


_EXPECTED_VALUES = {
    "factors_affecting_reserves": 4,
    "memorandum_items": 4,
    "consolidated_condition": 3,
    "condition_by_bank": len(RESERVE_BANKS) + 1,
}


def banks_add_up(values: Sequence[float | None]) -> bool:
    """Trust a per-Reserve-Bank row only if it has 13 numbers and the 12 banks sum to the total.

    This rejects the pre-2009 layouts whose digits are printed with stray spaces,
    which would otherwise split into the wrong number of columns or wrong values.
    """
    if len(values) != len(RESERVE_BANKS) + 1 or any(v is None for v in values):
        return False
    total, banks = values[0], values[1:]
    return abs(total - sum(banks)) <= max(15.0, 0.001 * abs(total))  # type: ignore[operator,arg-type]


def _is_title(lines: Sequence[RawLine], i: int) -> bool:
    text = lines[i].text.strip()
    if not text or text.upper().startswith("H.4.1") or text.lower() == "millions of dollars":
        return False
    return any(ln.text.strip().lower() == "millions of dollars" for ln in lines[i + 1 : i + 3])


def _title_text(lines: Sequence[RawLine], i: int) -> tuple[str | None, str]:
    text = lines[i].text.strip()
    if i > 0 and lines[i - 1].text.strip().lower().endswith(" and"):  # 2000-era two-line title
        text = lines[i - 1].text.strip() + " " + text
    number = None
    m = _TABLE_NUMBER.match(text)
    if m:
        number, text = m.group(1), text[m.end() :]
    return number, _TITLE_TRAILERS.sub("", text).strip()


def _has_footnote_marker(text: str) -> bool:
    return bool(re.search(r"(?:[A-Za-z)]\d{1,2}(?:,\d{1,2})*|\(\d[\d,]*\))\s*$", text.strip()))


def _is_continuation(prev: RawLine, cur: RawLine, nxt: RawLine | None) -> bool:
    """Decide whether ``cur`` is the second half of a label that ``prev`` started.

    Checked in order: lower-case start or a dangling connector means yes; a
    footnote marker or a section word on ``prev`` means ``prev`` was a complete
    heading; otherwise a more-indented line that has no sibling after it is the
    wrapped tail of ``prev`` (a heading has at least two children).
    """
    p, c = prev.text.strip(), cur.text.strip()
    if c[:1].islower() or _CONNECTOR_END.search(p) or p.count("(") > p.count(")"):
        return True
    if _has_footnote_marker(p) or p.lower() in _SECTION_WORDS or (p.isupper() and len(p.split()) <= 2):
        return False
    return cur.x0 > prev.x0 + 2 and (nxt is None or nxt.x0 <= prev.x0 + 2)


@dataclass(frozen=True)
class _Level:
    """One open row in the indentation hierarchy."""

    indent: float
    label: str
    is_heading: bool  # a line without numbers; only these may parent a total


_DANGLING_END = re.compile(r"\b(?:over|to|within|from|than|under)$", re.IGNORECASE)  # "... Over 10" is a header
_BUCKET_LABEL = re.compile(r"\b(?:days|years?)\b|^total$", re.IGNORECASE)


@dataclass
class _Table:
    """Parsing state for the table being read on the current page."""

    number: str | None
    title: str
    key: str
    page: int
    seen_row: bool = False
    pending: list[RawLine] = field(default_factory=list)  # lines without numbers since the last row
    stack: list[_Level] = field(default_factory=list)

    def read_line(self, line_no: int, line: RawLine, nxt: RawLine | None) -> TableLine | None:
        """Consume one line; return a row when the line completes one."""
        text = line.text.strip()
        label, tokens = split_label_values(text)
        expected = _EXPECTED_VALUES.get(self.key)
        if expected and len(tokens) == expected + 1 and re.fullmatch(r"(?:19|20)\d\d", tokens[0]):
            label, tokens = f"{label} {tokens[0]}", tokens[1:]  # "... Facilities 2020" ends in a year, not a value
        if not tokens:
            self.pending.append(line)
            return None
        if not label or is_header_row(label) or _DANGLING_END.search(label) or len(label) > 120:
            self.pending = []  # a column-header or prose line: nothing before it belongs to a row label
            return None

        wrapped = self._take_wrapped(RawLine(label, line.x0), nxt)
        full_label = clean_label(" ".join([w.text.strip() for w in wrapped] + [label]))
        if not full_label:
            return None
        indent = wrapped[0].x0 if wrapped else line.x0
        row = self._build_row(line_no, full_label, indent, tokens, " ".join([w.text.strip() for w in wrapped] + [text]))
        self.seen_row = True
        if not full_label.lower().startswith("total"):  # a total closes its group; nothing nests under it
            _push(self.stack, _Level(indent, full_label, is_heading=False))
        return row

    def _take_wrapped(self, first: RawLine, nxt: RawLine | None) -> list[RawLine]:
        """Pop the wrapped start of this row's label off ``pending``; earlier pending lines become headings."""
        wrapped: list[RawLine] = []
        while self.pending and _is_continuation(self.pending[-1], first, nxt):
            first = self.pending.pop()
            wrapped.insert(0, first)
        if self.seen_row:  # before the first row, leftover lines are column headers
            for heading in self.pending:
                _push(self.stack, _Level(heading.x0, clean_label(heading.text), is_heading=True))
        self.pending = []
        return wrapped

    def _build_row(self, line_no: int, label: str, indent: float, tokens: list[str], raw: str) -> TableLine:
        is_total = label.lower().startswith("total")
        parents = [lvl.label for lvl in _ancestors(self.stack, indent) if lvl.is_heading or not is_total]
        values, ok = parse_values(tokens)
        columns = columns_for(self.key, len(values))
        if self.key == "maturity_distribution" and _BUCKET_LABEL.search(label):
            columns = [f"col_{j}" for j in range(len(values))]  # pre-2003 layout: rows are maturity buckets
            parents = []
        if self.key == "condition_by_bank":
            ok = ok and banks_add_up(values)
        return TableLine(
            table_number=self.number,
            table_key=self.key,
            table_title=self.title,
            page=self.page,
            line_no=line_no,
            label=label,
            label_norm=normalize_label(label),
            parent=parents[-1] if parents else None,
            path=" > ".join([*parents, label]),
            indent=round(indent, 1),
            columns=columns if ok else [],
            values=values if ok else [],
            parse_ok=ok,
            raw=raw,
        )


def parse_page_lines(pages: Sequence[Sequence[RawLine]]) -> list[TableLine]:
    """Turn the positioned text lines of each page into table rows (pure function, used by tests)."""
    rows: list[TableLine] = []
    for page_no, lines in enumerate(pages):
        table: _Table | None = None
        for i, line in enumerate(lines):
            text = line.text.strip()
            if not text:
                continue
            if _is_title(lines, i):
                number, title = _title_text(lines, i)
                table = _Table(number, title, table_key_for(title), page_no)
                continue
            if table is None or text.lower() == "millions of dollars" or text.upper().startswith("H.4.1"):
                continue
            if _REGION_END.match(text):  # footnotes or the note line: the table's rows are over
                table = None
                continue
            nxt = next((ln for ln in lines[i + 1 :] if ln.text.strip()), None)
            row = table.read_line(i, line, nxt)
            if row is not None:
                rows.append(row)
    return rows


def _ancestors(stack: list[_Level], indent: float) -> list[_Level]:
    while stack and stack[-1].indent >= indent - 1.5:
        stack.pop()
    return list(stack)


def _push(stack: list[_Level], level: _Level) -> None:
    _ancestors(stack, level.indent)
    if level.label:
        stack.append(level)


def read_pdf_lines(pdf_path: Path) -> list[list[RawLine]]:
    import pdfplumber  # noqa: PLC0415 -- heavy import, only needed when reading PDFs

    with pdfplumber.open(pdf_path) as pdf:
        return [[RawLine(ln["text"], float(ln["x0"])) for ln in page.extract_text_lines()] for page in pdf.pages]


def parse_filing_tables(pdf_path: Path) -> list[TableLine]:
    return parse_page_lines(read_pdf_lines(pdf_path))
