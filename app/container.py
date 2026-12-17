"""Application wide singletons created at startup and closed at shutdown."""

from dataclasses import dataclass
from typing import Self

from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.db.session import create_engine, create_session_factory, init_models
from app.services.embeddings import EmbeddingProvider, OpenAIEmbeddingProvider
from app.services.llm import ChatLLM, OpenAIChatLLM
from app.services.memory import ChatMemory
from app.services.vector_store import QdrantVectorStore, VectorStore


@dataclass(slots=True)
class Container:
    settings: Settings
    engine: AsyncEngine
    session_factory: async_sessionmaker[AsyncSession]
    redis: Redis
    qdrant: AsyncQdrantClient
    openai: AsyncOpenAI
    embedder: EmbeddingProvider
    vector_store: VectorStore
    llm: ChatLLM
    memory: ChatMemory

    @classmethod
    async def create(cls, settings: Settings) -> Self:
        engine = create_engine(settings.database_url)
        await init_models(engine)

        redis = Redis.from_url(settings.redis_url, decode_responses=True)
        qdrant = AsyncQdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key.get_secret_value()
            if settings.qdrant_api_key
            else None,
        )
        openai = AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value())

        vector_store = QdrantVectorStore(
            qdrant, settings.qdrant_collection, settings.embedding_dimensions
        )
        await vector_store.ensure_collection()

        return cls(
            settings=settings,
            engine=engine,
            session_factory=create_session_factory(engine),
            redis=redis,
            qdrant=qdrant,
            openai=openai,
            embedder=OpenAIEmbeddingProvider(
                openai, settings.embedding_model, settings.embedding_dimensions
            ),
            vector_store=vector_store,
            llm=OpenAIChatLLM(openai, settings.chat_model),
            memory=ChatMemory(redis, settings.session_ttl_seconds),
        )

    async def close(self) -> None:
        await self.redis.aclose()
        await self.qdrant.close()
        await self.openai.close()
        await self.engine.dispose()
