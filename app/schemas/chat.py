"""Schemas for the Conversational RAG API."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.booking import BookingRead


class Intent(StrEnum):
    QUESTION = "question"
    BOOKING = "booking"


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    session_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9_\-:.]+$",
        description="Reuse the returned id to continue a conversation.",
    )
    message: str = Field(min_length=1, max_length=4000)


class SourceChunk(BaseModel):
    document_id: str
    filename: str
    chunk_index: int
    score: float
    text: str


class ChatResponse(BaseModel):
    session_id: str
    intent: Intent
    answer: str
    sources: list[SourceChunk] = Field(default_factory=list)
    booking: BookingRead | None = None
