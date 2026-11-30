"""Markdown chunking: split by headings first, then by overlapping character windows."""

import hashlib
import re
from dataclasses import dataclass
from datetime import date
from typing import Literal

Lang = Literal["en", "pt"]

_HEADING = re.compile(r"^#{1,2}\s")
_FENCE = re.compile(r"^\s*(```|~~~)")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str
    source: str
    topic: str
    lang: Lang
    updated_at: date


def make_chunk_id(source: str, ordinal: int) -> str:
    """Stable id: first 16 hex chars of sha1(`source:ordinal`)."""
    return hashlib.sha1(f"{source}:{ordinal}".encode()).hexdigest()[:16]


def _split_sections(text: str) -> list[str]:
    """Split at `#`/`##` headings, ignoring `#` lines inside fenced code blocks."""
    sections: list[list[str]] = [[]]
    in_fence = False
    for line in text.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        elif not in_fence and _HEADING.match(line) and sections[-1]:
            sections.append([])
        sections[-1].append(line)
    return ["\n".join(lines).strip() for lines in sections if "".join(lines).strip()]


def _merge_tiny(sections: list[str], min_chars: int) -> list[str]:
    """Prepend sections shorter than `min_chars` (e.g. a lone heading) to the next one."""
    merged: list[str] = []
    carry = ""
    for section in sections:
        section = f"{carry}\n{section}" if carry else section
        if len(section) < min_chars:
            carry = section
            continue
        merged.append(section)
        carry = ""
    if carry:
        if merged:
            merged[-1] = f"{merged[-1]}\n{carry}"
        else:
            merged.append(carry)
    return merged


def _windows(text: str, max_chars: int, overlap: int) -> list[str]:
    """Overlapping windows of at most `max_chars`, cut at whitespace when possible."""
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            # Prefer cutting at a newline or space in the second half of the window.
            cut = max(text.rfind("\n", start, end), text.rfind(" ", start, end))
            if cut > start + max_chars // 2:
                end = cut
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
        # Start the next window at a word boundary, still inside the overlap.
        gaps = [i for i in (text.find(" ", start, end), text.find("\n", start, end)) if i >= 0]
        if gaps:
            start = min(gaps) + 1
    return [p for p in pieces if p]


def chunk_markdown(
    text: str,
    *,
    source: str,
    topic: str,
    lang: Lang = "en",
    updated_at: date,
    max_chars: int = 1500,
    overlap: int = 200,
    min_chars: int = 50,
) -> list[Chunk]:
    """Split a markdown document into chunks of at most `max_chars` characters.

    Sections delimited by `#`/`##` headings are kept whole when they fit; longer
    sections are split into windows that overlap by `overlap` characters. Pieces
    shorter than `min_chars` are merged into a neighbour (or dropped if alone).
    """
    sections = _merge_tiny(_split_sections(text), min_chars)
    pieces = [p for s in sections for p in _windows(s, max_chars, overlap)]
    pieces = [p for p in pieces if len(p) >= min_chars]
    return [
        Chunk(
            chunk_id=make_chunk_id(source, i),
            text=piece,
            source=source,
            topic=topic,
            lang=lang,
            updated_at=updated_at,
        )
        for i, piece in enumerate(pieces)
    ]
