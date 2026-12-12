import re
from dataclasses import dataclass, field

from rag.models import Document
from rag.topic_chunking import markdown_topics


@dataclass(frozen=True)
class DocumentChunk:
    """A retrieval-ready chunk derived from a source document."""

    content: str
    source: str
    category: str
    chunk_id: str
    metadata: dict[str, str] = field(default_factory=dict)


_HEADING_RE = re.compile(r"^#{1,6}\s+.+$")
_DEFAULT_CHUNK_OVERLAP = 120


def _split_markdown_sections(content: str) -> list[str]:
    """Split Markdown at headings while keeping each heading with its section."""

    sections: list[str] = []
    current: list[str] = []

    for line in content.splitlines():
        if _HEADING_RE.match(line.strip()) and current:
            section = "\n".join(current).strip()
            if section:
                sections.append(section)
            current = []
        current.append(line)

    section = "\n".join(current).strip()
    if section:
        sections.append(section)

    return sections


def _split_long_section(section: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split an oversized section on paragraph boundaries, then words if needed."""

    if len(section) <= chunk_size:
        return [section]

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", section) if part.strip()]
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current.strip())

        if len(paragraph) <= chunk_size:
            overlap = chunks[-1][-chunk_overlap:] if chunks and chunk_overlap else ""
            current = f"{overlap}\n\n{paragraph}".strip() if overlap else paragraph
            if len(current) > chunk_size:
                current = ""
                chunks.extend(_split_words(paragraph, chunk_size, chunk_overlap))
        else:
            chunks.extend(_split_words(paragraph, chunk_size, chunk_overlap))
            current = ""

    if current:
        chunks.append(current.strip())

    return chunks


def _split_words(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    words = text.split()
    chunks: list[str] = []
    current_words: list[str] = []

    for word in words:
        candidate = " ".join([*current_words, word])
        if current_words and len(candidate) > chunk_size:
            chunks.append(" ".join(current_words))
            overlap_text = chunks[-1][-chunk_overlap:] if chunk_overlap else ""
            current_words = overlap_text.split() if overlap_text else []
        current_words.append(word)

    if current_words:
        chunks.append(" ".join(current_words))

    return chunks


def chunk_document(
    document: Document,
    *,
    chunk_size: int = 900,
    chunk_overlap: int | None = None,
) -> list[DocumentChunk]:
    """Create deterministic Markdown-aware chunks from a source document."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    # When overlap is omitted, adapt the project default to the requested
    # chunk size. An explicitly supplied overlap must still be valid.
    if chunk_overlap is None:
        effective_overlap = min(_DEFAULT_CHUNK_OVERLAP, max(0, chunk_size - 1))
    else:
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        effective_overlap = chunk_overlap

    sections = _split_markdown_sections(document.content)
    chunks: list[DocumentChunk] = []

    for section in sections:
        chunks.extend(
            DocumentChunk(
                content=content,
                source=document.source,
                category=document.category,
                chunk_id=f"{document.source}::chunk-{index}",
                metadata={
                    **document.metadata,
                    "chunk_index": str(index),
                },
            )
            for index, content in enumerate(
                _split_long_section(section, chunk_size, effective_overlap)
            )
        )

    # Re-index globally because a document can produce multiple sections.
    return [
        DocumentChunk(
            content=chunk.content,
            source=chunk.source,
            category=chunk.category,
            chunk_id=f"{document.source}::chunk-{index}",
            metadata={**chunk.metadata, "chunk_index": str(index)},
        )
        for index, chunk in enumerate(chunks)
    ]


def chunk_documents(
    documents: list[Document],
    *,
    chunk_size: int = 900,
    chunk_overlap: int | None = None,
    strategy: str = "section",
) -> list[DocumentChunk]:
    """Chunk a collection of documents while preserving source order.

    Document strategy emits one complete document per vector, intended for
    the short-document retrieval experiment. It bypasses size and overlap.
    Topic strategy keeps one sentence/list item and its headings per vector;
    it rejects an oversized intact unit instead of cutting it mid-statement.
    """
    if strategy == "document":
        return [
            DocumentChunk(
                content=document.content,
                source=document.source,
                category=document.category,
                chunk_id=f"{document.source}::document",
                metadata={**document.metadata, "chunk_index": "0"},
            )
            for document in documents
        ]
    if strategy == "topic":
        # Preserve complete content units and their headings. Unlike section
        # chunking there is no arbitrary overlapping character window.
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")
        chunks = []
        for document in documents:
            for index, topic in enumerate(markdown_topics(document.content)):
                if len(topic.content) > chunk_size:
                    raise ValueError(
                        f"{document.source}: topic exceeds chunk_size; "
                        "increase the limit or split the source into complete statements"
                    )
                chunks.append(DocumentChunk(
                    content=topic.content,
                    source=document.source,
                    category=document.category,
                    chunk_id=f"{document.source}::topic-{index}",
                    metadata={
                        **document.metadata,
                        "chunk_index": str(index),
                        "topic_heading": topic.heading,
                    },
                ))
        return chunks
    if strategy != "section":
        raise ValueError(f"Unknown chunking strategy: {strategy}")

    chunks: list[DocumentChunk] = []
    for document in documents:
        chunks.extend(
            chunk_document(
                document,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return chunks
