"""Тести Pydantic-схем інструментів: коректні та некоректні входи.

Запуск: pytest tests/test_schemas.py -v
"""

from datetime import date

import pytest
from pydantic import ValidationError

from domain.hotel import RoomType, Status, days_from_today
from domain.schemas import (
    AvailabilityInput,
    BookRoomInput,
    CancelBookingInput,
    ListBookingsInput,
    RefundInput,
)


def stay(**changes) -> dict:
    """Коректні параметри проживання; окремі поля можна підмінити."""
    params = {
        "room_type": "люкс",
        "check_in": days_from_today(5),
        "nights": 2,
        "guests": 2,
    }
    return {**params, **changes}


def test_status_is_normalized():
    params = ListBookingsInput(status="  Підтверджено ")
    assert params.status == Status.CONFIRMED


def test_status_is_optional():
    assert ListBookingsInput().status is None


def test_unknown_status_is_rejected():
    with pytest.raises(ValidationError, match="Невідомий статус"):
        ListBookingsInput(status="загублено")


@pytest.mark.parametrize("raw", ["HB-100002", "hb-100002", " hb 100002 ", "HB100002"])
def test_booking_id_is_normalized(raw):
    assert RefundInput(booking_id=raw).booking_id == "HB-100002"


@pytest.mark.parametrize("raw", ["HB-12", "100002", "AB-100002", "HB-1000022", ""])
def test_bad_booking_id_is_rejected(raw):
    with pytest.raises(ValidationError, match="HB-XXXXXX"):
        CancelBookingInput(booking_id=raw)


def test_stay_params_are_valid():
    params = AvailabilityInput(**stay(room_type=" ЛЮКС ", nights="3"))
    assert params.room_type == RoomType.LUX
    assert params.check_in == date.fromisoformat(days_from_today(5))
    assert params.nights == 3
    assert params.breakfast is False


def test_unknown_room_type_is_rejected():
    with pytest.raises(ValidationError, match="Невідомий тип номера"):
        AvailabilityInput(**stay(room_type="пентхаус"))


def test_check_in_with_bad_format_is_rejected():
    with pytest.raises(ValidationError, match="РРРР-ММ-ДД"):
        BookRoomInput(**stay(check_in="15.01.2027"))


def test_check_in_in_the_past_is_rejected():
    with pytest.raises(ValidationError, match="уже минула"):
        BookRoomInput(**stay(check_in=days_from_today(-1)))


def test_check_in_today_is_allowed():
    params = BookRoomInput(**stay(check_in=days_from_today(0)))
    assert params.check_in == date.today()


def test_check_in_too_far_ahead_is_rejected():
    with pytest.raises(ValidationError, match="на рік наперед"):
        AvailabilityInput(**stay(check_in=days_from_today(400)))


@pytest.mark.parametrize("nights", [0, 31, -2])
def test_nights_out_of_range_are_rejected(nights):
    with pytest.raises(ValidationError, match="Кількість ночей"):
        AvailabilityInput(**stay(nights=nights))


@pytest.mark.parametrize("guests", [0, 5])
def test_guests_out_of_range_are_rejected(guests):
    with pytest.raises(ValidationError, match="Кількість гостей"):
        BookRoomInput(**stay(guests=guests))


def test_missing_required_fields_are_rejected():
    with pytest.raises(ValidationError) as error:
        BookRoomInput(room_type="люкс")
    missing = {item["loc"][0] for item in error.value.errors()}
    assert missing == {"check_in", "nights", "guests"}
