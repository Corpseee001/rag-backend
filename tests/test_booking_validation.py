import datetime as dt

import pytest
from pydantic import ValidationError

from app.schemas.booking import BookingCreate

FUTURE = (dt.date.today() + dt.timedelta(days=7)).isoformat()


def test_valid_booking() -> None:
    booking = BookingCreate.model_validate(
        {"name": "Asha Rai", "email": "asha@example.com", "date": FUTURE, "time": "14:30"}
    )
    assert booking.time == dt.time(14, 30)


@pytest.mark.parametrize(
    ("field", "value"),
    [("email", "not-an-email"), ("date", "2001-01-01"), ("time", "25:99")],
)
def test_invalid_fields_are_reported(field: str, value: str) -> None:
    payload = {"name": "Asha Rai", "email": "asha@example.com", "date": FUTURE, "time": "14:30"}
    payload[field] = value
    with pytest.raises(ValidationError) as info:
        BookingCreate.model_validate(payload)
    assert info.value.errors()[0]["loc"] == (field,)


def test_missing_fields_are_reported() -> None:
    with pytest.raises(ValidationError) as info:
        BookingCreate.model_validate({"name": "Asha Rai"})
    assert {e["loc"][0] for e in info.value.errors()} == {"email", "date", "time"}
