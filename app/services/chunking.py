"""Chunking strategies, selectable at ingestion time."""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

from app.core.exceptions import InvalidParametersError
from app.schemas.ingestion import ChunkingStrategyName

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True, slots=True)
class Chunk:
    index: int
    text: str


class Chunker(Protocol):
    @property
    def chunk_size(self) -> int: ...

    @property
    def chunk_overlap(self) -> int: ...

    def chunk(self, text: str) -> list[Chunk]: ...


class FixedSizeChunker:
    """Sliding character window that snaps to word boundaries, with overlap."""

    def __init__(self, chunk_size: int, chunk_overlap: int) -> None:
        if chunk_overlap < 0 or chunk_overlap >= chunk_size // 2:
            raise InvalidParametersError(
                "chunk_overlap must be at least 0 and less than half of chunk_size."
            )
        self._size = chunk_size
        self._overlap = chunk_overlap

    @property
    def chunk_size(self) -> int:
        return self._size

    @property
    def chunk_overlap(self) -> int:
        return self._overlap

    def chunk(self, text: str) -> list[Chunk]:
        text = " ".join(text.split())
        pieces: list[str] = []
        start = 0
        while start < len(text):
            end = min(start + self._size, len(text))
            if end < len(text):
                boundary = text.rfind(" ", start + self._size // 2, end)
                if boundary != -1:
                    end = boundary
            piece = text[start:end].strip()
            if piece:
                pieces.append(piece)
            if end >= len(text):
                break
            next_start = max(end - self._overlap, start + 1)
            space = text.find(" ", next_start, end)
            start = space + 1 if space != -1 else next_start
        return [Chunk(index=i, text=piece) for i, piece in enumerate(pieces)]


class ParagraphChunker:
    """Packs whole paragraphs (falling back to sentences) up to a size limit."""

    def __init__(self, chunk_size: int) -> None:
        self._size = chunk_size

    @property
    def chunk_size(self) -> int:
        return self._size

    @property
    def chunk_overlap(self) -> int:
        return 0

    def chunk(self, text: str) -> list[Chunk]:
        pieces: list[str] = []
        buffer: list[str] = []
        length = 0
        for unit in self._units(text):
            added = len(unit) + (1 if buffer else 0)
            if buffer and length + added > self._size:
                pieces.append(" ".join(buffer))
                buffer, length, added = [], 0, len(unit)
            buffer.append(unit)
            length += added
        if buffer:
            pieces.append(" ".join(buffer))
        return [Chunk(index=i, text=piece) for i, piece in enumerate(pieces)]

    def _units(self, text: str) -> Iterator[str]:
        for paragraph in _PARAGRAPH_BREAK.split(text):
            paragraph = " ".join(paragraph.split())
            if not paragraph:
                continue
            if len(paragraph) <= self._size:
                yield paragraph
                continue
            for sentence in _SENTENCE_BREAK.split(paragraph):
                for offset in range(0, len(sentence), self._size):
                    yield sentence[offset : offset + self._size]


def create_chunker(
    strategy: ChunkingStrategyName, chunk_size: int, chunk_overlap: int
) -> Chunker:
    if strategy is ChunkingStrategyName.FIXED_SIZE:
        return FixedSizeChunker(chunk_size, chunk_overlap)
    return ParagraphChunker(chunk_size)
