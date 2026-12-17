"""Slot filling and persistence for interview bookings."""

from dataclasses import dataclass

from pydantic import ValidationError

from app.db.models import BookingRecord
from app.db.repositories import BookingRepository
from app.schemas.booking import BookingCreate, BookingRead
from app.services.memory import ChatMemory

_FIELD_ORDER = ("name", "email", "date", "time")
_FIELD_LABELS = {
    "name": "full name",
    "email": "email address",
    "date": "preferred date",
    "time": "preferred time",
}


@dataclass(frozen=True, slots=True)
class BookingOutcome:
    reply: str
    booking: BookingRead | None = None


class BookingService:
    def __init__(self, memory: ChatMemory, repository: BookingRepository) -> None:
        self._memory = memory
        self._repository = repository

    async def handle_turn(
        self, session_id: str, draft: dict[str, str], slots: dict[str, str]
    ) -> BookingOutcome:
        draft = {**draft, **slots}
        try:
            data = BookingCreate.model_validate(draft)
        except ValidationError as exc:
            missing: set[str] = set()
            invalid: set[str] = set()
            for error in exc.errors():
                field = str(error["loc"][0])
                if error["type"] == "missing":
                    missing.add(field)
                else:
                    invalid.add(field)
                    draft.pop(field, None)
            await self._memory.save_booking_draft(session_id, draft)
            return BookingOutcome(reply=self._follow_up(missing, invalid))

        record = await self._repository.add(
            BookingRecord(
                session_id=session_id,
                name=data.name,
                email=str(data.email),
                interview_date=data.date,
                interview_time=data.time,
            )
        )
        await self._memory.clear_booking_draft(session_id)
        reply = (
            f"Your interview is booked, {record.name}. "
            f"Date: {record.interview_date.isoformat()}, time: {record.interview_time.strftime('%H:%M')}. "
            f"Booking reference: {record.id}."
        )
        return BookingOutcome(reply=reply, booking=BookingRead.from_record(record))

    @staticmethod
    def _follow_up(missing: set[str], invalid: set[str]) -> str:
        parts: list[str] = []
        if invalid:
            labels = _join(_labels(invalid))
            parts.append(f"I could not use the {labels} you gave. Please check and send it again.")
        if missing:
            labels = _join(_labels(missing))
            parts.append(f"To book your interview I still need your {labels}.")
        return " ".join(parts)


def _labels(fields: set[str]) -> list[str]:
    return [_FIELD_LABELS[f] for f in _FIELD_ORDER if f in fields]


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]
