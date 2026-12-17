import pytest

from app.core.exceptions import InvalidParametersError
from app.schemas.ingestion import ChunkingStrategyName
from app.services.chunking import FixedSizeChunker, ParagraphChunker, create_chunker

TEXT = ("Alpha beta gamma. " * 40 + "\n\n") * 5


def test_fixed_size_respects_limit_and_indexes() -> None:
    chunks = FixedSizeChunker(200, 40).chunk(TEXT)
    assert len(chunks) > 1
    assert all(len(c.text) <= 200 for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_fixed_size_overlap_shares_text() -> None:
    chunks = FixedSizeChunker(200, 40).chunk(TEXT)
    assert chunks[0].text.split()[-1] in chunks[1].text


def test_fixed_size_rejects_large_overlap() -> None:
    with pytest.raises(InvalidParametersError):
        FixedSizeChunker(200, 150)


def test_paragraph_packs_without_exceeding_limit() -> None:
    chunks = ParagraphChunker(900).chunk(TEXT)
    assert len(chunks) >= 5
    assert all(len(c.text) <= 900 for c in chunks)


def test_paragraph_splits_oversized_sentence() -> None:
    chunks = ParagraphChunker(100).chunk("x" * 450)
    assert [len(c.text) for c in chunks] == [100, 100, 100, 100, 50]


def test_empty_text_yields_no_chunks() -> None:
    assert create_chunker(ChunkingStrategyName.FIXED_SIZE, 200, 20).chunk("   ") == []
    assert create_chunker(ChunkingStrategyName.PARAGRAPH, 200, 0).chunk("") == []
