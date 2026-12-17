"""Document Ingestion API."""

from typing import Annotated

from fastapi import APIRouter, File, Form, UploadFile, status

from app.api.dependencies import IngestionServiceDep
from app.core.exceptions import FileTooLargeError
from app.schemas.ingestion import ChunkingStrategyName, DocumentRead

router = APIRouter(prefix="/documents", tags=["Document Ingestion"])


@router.post("", response_model=DocumentRead, status_code=status.HTTP_201_CREATED)
async def upload_document(
    service: IngestionServiceDep,
    file: Annotated[UploadFile, File(description="A .pdf or .txt file.")],
    chunking_strategy: Annotated[
        ChunkingStrategyName, Form(description="fixed_size or paragraph.")
    ] = ChunkingStrategyName.FIXED_SIZE,
    chunk_size: Annotated[int, Form(ge=100, le=4000)] = 800,
    chunk_overlap: Annotated[int, Form(ge=0, le=2000)] = 100,
) -> DocumentRead:
    data = await file.read(service.max_upload_bytes + 1)
    if len(data) > service.max_upload_bytes:
        raise FileTooLargeError(f"File exceeds {service.max_upload_bytes} bytes.")
    record = await service.ingest(
        filename=file.filename or "",
        content_type=file.content_type or "application/octet-stream",
        data=data,
        strategy=chunking_strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return DocumentRead.model_validate(record)


@router.get("/{document_id}", response_model=DocumentRead)
async def get_document(document_id: str, service: IngestionServiceDep) -> DocumentRead:
    return DocumentRead.model_validate(await service.get_document(document_id))
