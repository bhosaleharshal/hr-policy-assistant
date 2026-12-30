"""Markdown handbook parser and chunking strategies.

Provides:
- Section-heading chunking (default): preserves chapter context, section IDs,
  Markdown tables, and filters out superseded policies (Appendix A).
- Fixed-size word chunking with overlap: used for benchmarking in RESEARCH.md.
- Automatic abbreviation extraction from Appendix B.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

CHAPTER_RE = re.compile(r"^##\s+(?:(\d+)\.\s+)?(.+?)\s*$")
SECTION_RE = re.compile(r"^###\s+([A-Z]\.\d+|\d+\.\d+)\s+(.+?)\s*$")
ABBREV_RE = re.compile(r"^-\s+([A-Z][A-Z0-9&]{1,6}):\s+(.+?)(?:\s*\([^)]*\))?\.?\s*$")


@dataclass(frozen=True)
class Section:
    """One numbered section (or fixed-size chunk) from the HR handbook."""

    section_id: str
    title: str
    chapter_id: str
    chapter_title: str
    body: str
    is_superseded: bool = False

    @property
    def full_title(self) -> str:
        return f"{self.section_id} {self.title}".strip()


def _is_superseded_section(section_id: str, title: str, chapter_title: str) -> bool:
    """Return True if a section belongs to superseded policies (e.g. Appendix A)."""
    sid_upper = section_id.upper()
    title_lower = title.lower()
    chap_lower = chapter_title.lower()
    return (
        sid_upper.startswith("A.")
        or "superseded" in title_lower
        or "superseded" in chap_lower
        or "appendix a" in chap_lower
    )


def parse_sections(markdown_text: str, exclude_superseded: bool = True) -> list[Section]:
    """Split the handbook Markdown into Section objects by `### <id> <title>` headings."""
    sections: list[Section] = []
    current_chapter_id = ""
    current_chapter_title = ""
    current_sec_id: str | None = None
    current_sec_title = ""
    body_lines: list[str] = []

    def flush() -> None:
        if current_sec_id is None:
            return
        body = "\n".join(body_lines).strip()
        superseded = _is_superseded_section(current_sec_id, current_sec_title, current_chapter_title)
        if not (exclude_superseded and superseded):
            sections.append(
                Section(
                    section_id=current_sec_id,
                    title=current_sec_title,
                    chapter_id=current_chapter_id,
                    chapter_title=current_chapter_title,
                    body=body,
                    is_superseded=superseded,
                )
            )

    for line in markdown_text.splitlines():
        sec_match = SECTION_RE.match(line)
        if sec_match:
            flush()
            current_sec_id = sec_match.group(1).strip()
            current_sec_title = sec_match.group(2).strip()
            body_lines = []
            continue

        chap_match = CHAPTER_RE.match(line)
        if chap_match:
            flush()
            current_sec_id = None
            current_sec_title = ""
            body_lines = []
            current_chapter_id = (chap_match.group(1) or "").strip()
            current_chapter_title = chap_match.group(2).strip()
            continue

        if current_sec_id is not None:
            body_lines.append(line)

    flush()
    return sections


def extract_abbreviations(markdown_text: str) -> dict[str, str]:
    """Extract abbreviation -> expansion pairs from Appendix B (or similar list)."""
    abbrevs: dict[str, str] = {}
    for line in markdown_text.splitlines():
        m = ABBREV_RE.match(line.strip())
        if m:
            short = m.group(1).strip().lower()
            expansion = m.group(2).strip().lower()
            abbrevs[short] = expansion
    return abbrevs


def chunk_fixed_size(
    markdown_text: str,
    chunk_words: int = 150,
    overlap: int = 30,
    exclude_superseded: bool = True,
) -> list[Section]:
    """Split each section's text into overlapping fixed-size word windows (for benchmarking)."""
    base_sections = parse_sections(markdown_text, exclude_superseded=exclude_superseded)
    chunks: list[Section] = []
    step = max(1, chunk_words - overlap)
    for sec in base_sections:
        words = sec.body.split()
        if len(words) <= chunk_words:
            chunks.append(sec)
            continue
        for start in range(0, len(words), step):
            window = " ".join(words[start : start + chunk_words])
            chunks.append(
                Section(
                    section_id=sec.section_id,
                    title=sec.title,
                    chapter_id=sec.chapter_id,
                    chapter_title=sec.chapter_title,
                    body=window,
                    is_superseded=sec.is_superseded,
                )
            )
            if start + chunk_words >= len(words):
                break
    return chunks
