"""Document ingestion pipeline: extract, chunk, embed, index, record metadata."""

import asyncio
import logging
import uuid

from sqlalchemy.exc import SQLAlchemyError

from app.core.exceptions import DocumentNotFoundError, EmptyDocumentError
from app.db.models import DocumentRecord
from app.db.repositories import DocumentRepository
from app.schemas.ingestion import ChunkingStrategyName
from app.services.chunking import create_chunker
from app.services.embeddings import EmbeddingProvider
from app.services.text_extraction import extract_text
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)


class IngestionService:
    def __init__(
        self,
        *,
        embedder: EmbeddingProvider,
        vector_store: VectorStore,
        documents: DocumentRepository,
        max_upload_bytes: int,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._documents = documents
        self.max_upload_bytes = max_upload_bytes

    async def ingest(
        self,
        *,
        filename: str,
        content_type: str,
        data: bytes,
        strategy: ChunkingStrategyName,
        chunk_size: int,
        chunk_overlap: int,
    ) -> DocumentRecord:
        chunker = create_chunker(strategy, chunk_size, chunk_overlap)
        text = await asyncio.to_thread(extract_text, filename, data)
        chunks = chunker.chunk(text)
        if not chunks:
            raise EmptyDocumentError("No extractable text found in the document.")

        vectors = await self._embedder.embed_documents([chunk.text for chunk in chunks])
        document_id = str(uuid.uuid4())
        await self._vector_store.upsert_chunks(document_id, filename, chunks, vectors)
        try:
            return await self._documents.add(
                DocumentRecord(
                    id=document_id,
                    filename=filename,
                    content_type=content_type,
                    size_bytes=len(data),
                    chunking_strategy=strategy.value,
                    chunk_size=chunker.chunk_size,
                    chunk_overlap=chunker.chunk_overlap,
                    chunk_count=len(chunks),
                    embedding_model=self._embedder.model_name,
                )
            )
        except SQLAlchemyError:
            logger.exception("Metadata write failed; removing vectors for %s", document_id)
            await self._vector_store.delete_document(document_id)
            raise

    async def get_document(self, document_id: str) -> DocumentRecord:
        record = await self._documents.get(document_id)
        if record is None:
            raise DocumentNotFoundError(f"Document {document_id} was not found.")
        return record
