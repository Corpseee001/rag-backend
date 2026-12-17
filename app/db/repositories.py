"""Persistence helpers. Each repository wraps one aggregate."""

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import BookingRecord, DocumentRecord


class DocumentRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def add(self, record: DocumentRecord) -> DocumentRecord:
        self._session.add(record)
        await self._session.commit()
        await self._session.refresh(record)
        return record

    async def get(self, document_id: str) -> DocumentRecord | None:
        return await self._session.get(DocumentRecord, document_id)


class BookingRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def add(self, record: BookingRecord) -> BookingRecord:
        self._session.add(record)
        await self._session.commit()
        await self._session.refresh(record)
        return record
