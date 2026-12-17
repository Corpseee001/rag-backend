"""FastAPI dependency providers."""

from collections.abc import AsyncIterator
from typing import Annotated, cast

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.container import Container
from app.db.repositories import BookingRepository, DocumentRepository
from app.services.analyzer import TurnAnalyzer
from app.services.booking_service import BookingService
from app.services.ingestion_service import IngestionService
from app.services.rag_service import ConversationalRagService


def get_container(request: Request) -> Container:
    return cast(Container, request.app.state.container)


ContainerDep = Annotated[Container, Depends(get_container)]


async def get_db_session(container: ContainerDep) -> AsyncIterator[AsyncSession]:
    async with container.session_factory() as session:
        yield session


SessionDep = Annotated[AsyncSession, Depends(get_db_session)]


def get_ingestion_service(container: ContainerDep, session: SessionDep) -> IngestionService:
    return IngestionService(
        embedder=container.embedder,
        vector_store=container.vector_store,
        documents=DocumentRepository(session),
        max_upload_bytes=container.settings.max_upload_bytes,
    )


def get_rag_service(container: ContainerDep, session: SessionDep) -> ConversationalRagService:
    return ConversationalRagService(
        top_k=container.settings.retrieval_top_k,
        history_limit=container.settings.chat_history_messages,
        embedder=container.embedder,
        vector_store=container.vector_store,
        llm=container.llm,
        memory=container.memory,
        analyzer=TurnAnalyzer(container.llm),
        bookings=BookingService(container.memory, BookingRepository(session)),
    )


IngestionServiceDep = Annotated[IngestionService, Depends(get_ingestion_service)]
RagServiceDep = Annotated[ConversationalRagService, Depends(get_rag_service)]
