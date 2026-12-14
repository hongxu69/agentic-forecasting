"""Section-aware chunking for general documents (FOMC statements, reports, transcripts).

Ported from ``00_RagPrototype.ipynb``'s ``semantic_chunk_document``. It
guarantees that:

1. a chunk never spans two named sections;
2. a chunk is built from whole blocks (paragraphs, or a whole bullet list), never
   cut mid-paragraph, except for a single block longer than ``max_chars``, which
   falls back to sentence-boundary splitting;
3. blocks are packed greedily up to ``max_chars``, so short paragraphs share a chunk.

H.4.1 filings do not use this chunker: their narrative text is pulled out of
table-heavy pages by ``narrative_extraction.py``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass


DEFAULT_SECTION_HEADERS: tuple[str, ...] = (
    "Financial Conditions",
    "Credit Markets",
    "Monetary Policy",
    "Liquidity and Market Functioning",
    "Risks to the Outlook",
)
_BULLET_PREFIXES = ("•", "- ", "o ", "* ")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


@dataclass(frozen=True)
class TextChunk:
    section: str
    text: str


def _split_into_blocks(text: str) -> list[str]:
    """Paragraphs are atomic blocks; a run of consecutive bullet paragraphs stays one block."""
    blocks: list[str] = []
    buffer = ""
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        block = paragraph.strip()
        if not block:
            continue
        if block.startswith(_BULLET_PREFIXES) and buffer.startswith(_BULLET_PREFIXES):
            buffer += "\n" + block
        else:
            if buffer:
                blocks.append(buffer)
            buffer = block
    if buffer:
        blocks.append(buffer)
    return blocks


def _split_sentence_safe(block: str, max_chars: int) -> list[str]:
    """Split one oversized block at sentence ends.

    The regex is naive about abbreviations such as "U.S." followed by a capital,
    so an occasional early break is possible; a sentence longer than
    ``max_chars`` is kept whole rather than cut.
    """
    chunks: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(block):
        if current and len(current) + len(sentence) + 1 > max_chars:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


def _sections(text: str, headers: Sequence[str]) -> list[tuple[str, str]]:
    if not headers:
        return [("unlabeled", text)]
    pattern = re.compile(r"(?m)^(" + "|".join(re.escape(h) for h in headers) + r")\s*$")
    matches = list(pattern.finditer(text))
    if not matches:
        return [("unlabeled", text)]
    sections: list[tuple[str, str]] = []
    if text[: matches[0].start()].strip():
        sections.append(("preamble", text[: matches[0].start()]))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections.append((m.group(1), text[m.end() : end]))
    return sections


def semantic_chunk_document(
    text: str,
    max_chars: int = 1200,
    section_headers: Sequence[str] = DEFAULT_SECTION_HEADERS,
) -> list[TextChunk]:
    """Split ``text`` into section-labelled chunks of at most about ``max_chars`` characters."""
    results: list[TextChunk] = []
    for section, section_text in _sections(text, section_headers):
        current = ""
        for block in _split_into_blocks(section_text):
            if len(block) > max_chars:
                if current:
                    results.append(TextChunk(section, current))
                    current = ""
                results.extend(TextChunk(section, piece) for piece in _split_sentence_safe(block, max_chars))
            elif current and len(current) + len(block) + 2 > max_chars:
                results.append(TextChunk(section, current))
                current = block
            else:
                current = f"{current}\n\n{block}".strip()
        if current:
            results.append(TextChunk(section, current))
    return results
