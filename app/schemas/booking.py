"""Schemas for interview bookings."""

import datetime as dt
from typing import Self

from pydantic import BaseModel, EmailStr, Field, field_validator

from app.db.models import BookingRecord


class BookingCreate(BaseModel):
    """Validated booking details. Dates are ISO (YYYY-MM-DD), times HH:MM."""

    name: str = Field(min_length=2, max_length=100)
    email: EmailStr
    date: dt.date
    time: dt.time

    @field_validator("name")
    @classmethod
    def _strip_name(cls, value: str) -> str:
        return value.strip()

    @field_validator("date")
    @classmethod
    def _not_in_past(cls, value: dt.date) -> dt.date:
        if value < dt.date.today():
            raise ValueError("Interview date must not be in the past.")
        return value


class BookingRead(BaseModel):
    id: str
    session_id: str
    name: str
    email: str
    date: dt.date
    time: dt.time
    created_at: dt.datetime

    @classmethod
    def from_record(cls, record: BookingRecord) -> Self:
        return cls(
            id=record.id,
            session_id=record.session_id,
            name=record.name,
            email=record.email,
            date=record.interview_date,
            time=record.interview_time,
            created_at=record.created_at,
        )
