"""Vector store abstraction and Qdrant implementation."""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.core.exceptions import ExternalServiceError
from app.services.chunking import Chunk


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    document_id: str
    filename: str
    chunk_index: int
    text: str
    score: float


class VectorStore(Protocol):
    async def ensure_collection(self) -> None: ...

    async def upsert_chunks(
        self,
        document_id: str,
        filename: str,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
    ) -> None: ...

    async def search(self, vector: Sequence[float], top_k: int) -> list[RetrievedChunk]: ...

    async def delete_document(self, document_id: str) -> None: ...


class QdrantVectorStore:
    _UPSERT_BATCH = 128

    def __init__(self, client: AsyncQdrantClient, collection: str, dimensions: int) -> None:
        self._client = client
        self._collection = collection
        self._dimensions = dimensions

    async def ensure_collection(self) -> None:
        if await self._client.collection_exists(self._collection):
            return
        await self._client.create_collection(
            collection_name=self._collection,
            vectors_config=VectorParams(size=self._dimensions, distance=Distance.COSINE),
        )

    async def upsert_chunks(
        self,
        document_id: str,
        filename: str,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
    ) -> None:
        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{chunk.index}")),
                vector=list(vector),
                payload={
                    "document_id": document_id,
                    "filename": filename,
                    "chunk_index": chunk.index,
                    "text": chunk.text,
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        try:
            for offset in range(0, len(points), self._UPSERT_BATCH):
                await self._client.upsert(
                    collection_name=self._collection,
                    points=points[offset : offset + self._UPSERT_BATCH],
                )
        except (UnexpectedResponse, ResponseHandlingException) as exc:
            raise ExternalServiceError("Vector store write failed.") from exc

    async def search(self, vector: Sequence[float], top_k: int) -> list[RetrievedChunk]:
        try:
            response = await self._client.query_points(
                collection_name=self._collection,
                query=list(vector),
                limit=top_k,
                with_payload=True,
            )
        except (UnexpectedResponse, ResponseHandlingException) as exc:
            raise ExternalServiceError("Vector store search failed.") from exc
        results: list[RetrievedChunk] = []
        for point in response.points:
            payload = point.payload or {}
            results.append(
                RetrievedChunk(
                    document_id=str(payload.get("document_id", "")),
                    filename=str(payload.get("filename", "")),
                    chunk_index=int(payload.get("chunk_index", 0)),
                    text=str(payload.get("text", "")),
                    score=float(point.score),
                )
            )
        return results

    async def delete_document(self, document_id: str) -> None:
        try:
            await self._client.delete(
                collection_name=self._collection,
                points_selector=FilterSelector(
                    filter=Filter(
                        must=[
                            FieldCondition(
                                key="document_id", match=MatchValue(value=document_id)
                            )
                        ]
                    )
                ),
            )
        except (UnexpectedResponse, ResponseHandlingException) as exc:
            raise ExternalServiceError("Vector store delete failed.") from exc
