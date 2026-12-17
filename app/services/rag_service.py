"""Custom conversational RAG orchestration (no chain abstractions)."""

import uuid

from app.schemas.chat import ChatMessage, ChatResponse, Intent, SourceChunk
from app.services.analyzer import TurnAnalyzer
from app.services.booking_service import BookingService
from app.services.embeddings import EmbeddingProvider
from app.services.llm import ChatLLM
from app.services.memory import ChatMemory
from app.services.vector_store import RetrievedChunk, VectorStore

_ANSWER_PROMPT = """You are a helpful assistant that answers questions using only the \
numbered context excerpts taken from the user's uploaded documents. Cite the excerpts you \
use as [1], [2], and so on. If the context does not contain the answer, say you could not \
find it in the documents. Keep answers concise."""


class ConversationalRagService:
    def __init__(
        self,
        *,
        top_k: int,
        history_limit: int,
        embedder: EmbeddingProvider,
        vector_store: VectorStore,
        llm: ChatLLM,
        memory: ChatMemory,
        analyzer: TurnAnalyzer,
        bookings: BookingService,
    ) -> None:
        self._top_k = top_k
        self._history_limit = history_limit
        self._embedder = embedder
        self._vector_store = vector_store
        self._llm = llm
        self._memory = memory
        self._analyzer = analyzer
        self._bookings = bookings

    async def chat(self, session_id: str | None, message: str) -> ChatResponse:
        session_id = session_id or str(uuid.uuid4())
        history = await self._memory.get_history(session_id, self._history_limit)
        draft = await self._memory.get_booking_draft(session_id)
        analysis = await self._analyzer.analyze(message, history, draft)

        sources: list[RetrievedChunk] = []
        if analysis.intent is Intent.BOOKING:
            outcome = await self._bookings.handle_turn(session_id, draft, analysis.slots())
            answer, booking = outcome.reply, outcome.booking
        else:
            booking = None
            query = analysis.standalone_question or message
            sources = await self._retrieve(query)
            answer = await self._generate(message, history, sources)

        await self._memory.append(
            session_id,
            [
                ChatMessage(role="user", content=message),
                ChatMessage(role="assistant", content=answer),
            ],
        )
        return ChatResponse(
            session_id=session_id,
            intent=analysis.intent,
            answer=answer,
            sources=[
                SourceChunk(
                    document_id=s.document_id,
                    filename=s.filename,
                    chunk_index=s.chunk_index,
                    score=s.score,
                    text=s.text,
                )
                for s in sources
            ],
            booking=booking,
        )

    async def _retrieve(self, query: str) -> list[RetrievedChunk]:
        vector = await self._embedder.embed_query(query)
        return await self._vector_store.search(vector, self._top_k)

    async def _generate(
        self, message: str, history: list[ChatMessage], sources: list[RetrievedChunk]
    ) -> str:
        context = (
            "\n\n".join(
                f"[{i}] ({chunk.filename}) {chunk.text}" for i, chunk in enumerate(sources, 1)
            )
            or "No relevant excerpts were found."
        )
        messages = [
            ChatMessage(role="system", content=_ANSWER_PROMPT),
            *history,
            ChatMessage(role="user", content=f"Context:\n{context}\n\nQuestion: {message}"),
        ]
        return await self._llm.complete(messages)
