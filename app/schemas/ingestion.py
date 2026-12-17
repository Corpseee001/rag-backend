"""Schemas for the Document Ingestion API."""

import datetime as dt
from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class ChunkingStrategyName(StrEnum):
    FIXED_SIZE = "fixed_size"
    PARAGRAPH = "paragraph"


class DocumentRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    content_type: str
    size_bytes: int
    chunking_strategy: ChunkingStrategyName
    chunk_size: int
    chunk_overlap: int
    chunk_count: int
    embedding_model: str
    created_at: dt.datetime
