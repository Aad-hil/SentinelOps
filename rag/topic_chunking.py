"""Query-independent Markdown topic units shared by chunking and text review."""
from __future__ import annotations

import re
from dataclasses import dataclass

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_HEADING = re.compile(r"^#{1,6}\s+(.+)$")
_LIST_MARKER = re.compile(r"^(?:[-*+]\s+|\d+[.)]\s+)")


@dataclass(frozen=True)
class MarkdownTopic:
    """A complete sentence or list item with its original heading context."""

    heading_lines: tuple[str, ...]
    heading: str
    text: str

    @property
    def content(self) -> str:
        return "\n".join((*self.heading_lines, self.text))


def markdown_topics(content: str) -> list[MarkdownTopic]:
    """Split short Markdown prose/list items without changing their meaning.

    This deterministic, document-structure-based strategy is appropriate for
    SentinelOps' short runbooks. It is not LLM semantic segmentation: sentence
    boundaries are heuristic and long indivisible statements remain intact.
    Headings provide context but are not emitted as standalone chunks.
    """
    topics: list[MarkdownTopic] = []
    title = ""
    section = ""
    title_line = ""
    section_line = ""
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = _HEADING.match(line)
        if match:
            if line.startswith("# "):
                title, section = match[1], ""
                title_line, section_line = line, ""
            else:
                section, section_line = match[1], line
            continue
        for sentence in _SENTENCE_BOUNDARY.split(_LIST_MARKER.sub("", line)):
            if sentence.strip():
                topics.append(MarkdownTopic(
                    tuple(part for part in (title_line, section_line) if part),
                    " / ".join(part for part in (title, section) if part),
                    sentence.strip(),
                ))
    return topics
