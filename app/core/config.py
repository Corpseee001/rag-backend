"""Application settings loaded from environment variables or a .env file."""

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "Conversational RAG Backend"

    database_url: str = "sqlite+aiosqlite:///./rag.db"
    redis_url: str = "redis://localhost:6379/0"

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "documents"

    openai_api_key: SecretStr
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536
    chat_model: str = "gpt-4o-mini"

    retrieval_top_k: int = Field(default=5, ge=1, le=20)
    chat_history_messages: int = Field(default=10, ge=0, le=50)
    session_ttl_seconds: int = Field(default=86_400, ge=60)
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, ge=1)


@lru_cache
def get_settings() -> Settings:
    return Settings()
