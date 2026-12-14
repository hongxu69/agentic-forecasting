"""Load documents of several formats into plain text with a leak-safe release date.

Productionized from ``00_RagPrototype.ipynb``. Supported formats: PDF, DOCX,
PPTX, plain text / Markdown, HTML and audio (MP3/WAV, transcribed with Whisper).

Every document gets a ``file_date``: an ``int`` in ``YYYYMMDDHHMM`` form giving
the earliest moment the document was public. The retriever's date filter relies
on it, so the rules lean late rather than early. A document dated too early
could be retrieved for a forecast made before it existed (look-ahead leakage).

Date resolution order:

1. A release line in the text: "For release at 2:00 p.m. EDT September 17, 2025"
   or "For Release at 4:30 P.M. Eastern time September 18, 2008".
2. An adoption / amendment line: "Adopted effective January 24, 2012; as amended
   effective August 22, 2025". The latest effective date wins.
3. ``YYYYMMDD`` in the file name, at end of day (23:59), because the release
   time is unknown.
4. ``YYYYMM`` in the file name, at the last minute of that month.
5. Otherwise ``None``. Such documents are excluded whenever a date filter is used.
"""

from __future__ import annotations

import calendar
import html
import re
from dataclasses import dataclass, field
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any


SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".pptx", ".txt", ".md", ".html", ".htm", ".mp3", ".wav")

_MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
_RELEASE_RE = re.compile(
    r"For\s+release\s+at\s+(\d{1,2})(?::(\d{2}))?\s*([ap])\.?\s*m\.?"
    r"(?:\s+(?:[ECMP][SD]T|Eastern\s+time))?\s+(" + _MONTHS + r")\s+(\d{1,2}),\s+(\d{4})",
    re.IGNORECASE,
)
_EFFECTIVE_RE = re.compile(
    r"(?:adopted|amended)\s+effective\s+(" + _MONTHS + r")\s+(\d{1,2}),\s+(\d{4})",
    re.IGNORECASE,
)
_FILENAME_DAY_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})(\d{2})(\d{2})(?!\d)")
_FILENAME_MONTH_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})(\d{2})(?!\d)")


@dataclass
class LoadedDocument:
    """One source document as plain text.

    ``pages`` holds per-page text for paged formats (PDF pages, PPTX slides) so
    chunks can record where they came from; ``text`` is all pages joined.
    """

    source_file: str
    doc_type: str
    file_date: int | None
    text: str
    pages: list[str] = field(default_factory=list)


def _month_number(name: str) -> int:
    return datetime.strptime(name.capitalize(), "%B").month


def _stamp(year: int, month: int, day: int, hour: int = 23, minute: int = 59) -> int:
    datetime(year, month, day, hour, minute)  # validates the calendar date
    return int(f"{year:04d}{month:02d}{day:02d}{hour:02d}{minute:02d}")


def date_from_text(text: str) -> int | None:
    """Release date from a document's opening text, as ``YYYYMMDDHHMM``, or ``None``."""
    m = _RELEASE_RE.search(text)
    if m:
        hour_s, minute_s, ampm, month, day, year = m.groups()
        hour = int(hour_s) % 12 + (12 if ampm.lower() == "p" else 0)
        return _stamp(int(year), _month_number(month), int(day), hour, int(minute_s or 0))
    effective = [_stamp(int(year), _month_number(month), int(day)) for month, day, year in _EFFECTIVE_RE.findall(text)]
    return max(effective) if effective else None


def date_from_filename(name: str) -> int | None:
    """``YYYYMMDD`` (end of day) or ``YYYYMM`` (end of month) from a file name, else ``None``."""
    stem = Path(name).stem
    m = _FILENAME_DAY_RE.search(stem)
    if m:
        year, month, day = map(int, m.groups())
        try:
            return _stamp(year, month, day)
        except ValueError:
            pass
    m = _FILENAME_MONTH_RE.search(stem)
    if m:
        year, month = map(int, m.groups())
        if 1 <= month <= 12:
            return _stamp(year, month, calendar.monthrange(year, month)[1])
    return None


def resolve_file_date(name: str, opening_text: str) -> int | None:
    """Apply the module's date-resolution order: text first, then the file name."""
    return date_from_text(opening_text[:4000]) or date_from_filename(name)


class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "noscript"}
    _BLOCK = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section", "article"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag in self._BLOCK:
            self.parts.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self.parts.append(data)


def _html_to_text(raw: str) -> str:
    parser = _TextExtractor()
    parser.feed(raw)
    text = html.unescape("".join(parser.parts))
    return re.sub(r"\n\s*\n\s*", "\n\n", text).strip()


_WHISPER_MODELS: dict[str, Any] = {}


def _transcribe(path: Path, whisper_model: str) -> str:
    import whisper  # noqa: PLC0415 -- heavy, only needed when audio is present

    if whisper_model not in _WHISPER_MODELS:
        _WHISPER_MODELS[whisper_model] = whisper.load_model(whisper_model)
    return str(_WHISPER_MODELS[whisper_model].transcribe(str(path))["text"])


def load_document(path: Path, whisper_model: str = "base") -> LoadedDocument:
    """Load one file into a :class:`LoadedDocument`.

    Raises ``ValueError`` for an unsupported extension.
    """
    ext = path.suffix.lower()
    pages: list[str] = []
    if ext == ".pdf":
        import pdfplumber  # noqa: PLC0415

        with pdfplumber.open(path) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
        doc_type = "pdf"
    elif ext == ".docx":
        import docx2txt  # noqa: PLC0415

        pages = [docx2txt.process(str(path)) or ""]
        doc_type = "docx"
    elif ext == ".pptx":
        from pptx import Presentation  # noqa: PLC0415

        for slide in Presentation(str(path)).slides:
            texts = [shape.text_frame.text for shape in slide.shapes if shape.has_text_frame]
            pages.append("\n\n".join(t for t in texts if t.strip()))
        doc_type = "pptx"
    elif ext in (".txt", ".md"):
        pages = [path.read_text(encoding="utf-8", errors="replace")]
        doc_type = "text"
    elif ext in (".html", ".htm"):
        pages = [_html_to_text(path.read_text(encoding="utf-8", errors="replace"))]
        doc_type = "html"
    elif ext in (".mp3", ".wav"):
        pages = [_transcribe(path, whisper_model)]
        doc_type = "audio"
    else:
        raise ValueError(f"Unsupported file type {ext!r} ({path.name}); supported: {SUPPORTED_EXTENSIONS}")

    text = "\n\n".join(pages)
    return LoadedDocument(
        source_file=path.name,
        doc_type=doc_type,
        file_date=resolve_file_date(path.name, text),
        text=text,
        pages=pages,
    )


def iter_supported_files(directory: Path) -> list[Path]:
    """Supported files directly under ``directory``, sorted by name."""
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
