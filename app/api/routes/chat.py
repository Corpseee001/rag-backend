"""Conversational RAG API."""

from fastapi import APIRouter

from app.api.dependencies import RagServiceDep
from app.schemas.chat import ChatRequest, ChatResponse

router = APIRouter(prefix="/chat", tags=["Conversational RAG"])


@router.post("", response_model=ChatResponse)
async def chat(request: ChatRequest, service: RagServiceDep) -> ChatResponse:
    return await service.chat(request.session_id, request.message)
