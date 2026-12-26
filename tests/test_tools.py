"""Unit-тести інструментів. Запуск: pytest tests/test_tools.py -v

Кожен інструмент повертає JSON-рядок {status, data} або {status, error}.
Дані для тестів підставляє фікстура hotel_data з conftest.py.
"""

import json

import pytest
from conftest import (
    ID_CANCELLED,
    ID_COMPLETED,
    ID_FREE,
    ID_PENALTY,
    ID_TODAY,
)
from domain.hotel import Status, days_from_today
from domain.tools import (
    TOOLS,
    book_room,
    calculate_refund,
    cancel_booking,
    check_availability,
    list_bookings,
)


def call(tool, **args) -> dict:
    """Викликає інструмент і розбирає його JSON-відповідь."""
    result = tool.invoke(args)
    assert isinstance(result, str)
    return json.loads(result)


def lux_soon(**changes) -> dict:
    """Люкс на дати бронювання ID_PENALTY: обидва люкси зайняті."""
    params = {
        "room_type": "люкс",
        "check_in": days_from_today(2),
        "nights": 3,
        "guests": 2,
    }
    return {**params, **changes}


@pytest.mark.parametrize("tool", TOOLS, ids=lambda t: t.name)
def test_bad_arguments_return_json_error(tool):
    result = call(tool, status="?", booking_id="?", room_type="?")
    assert result["status"] == "error"
    assert result["error"].startswith("Помилка валідації")


def test_list_bookings_returns_all():
    result = call(list_bookings)
    assert result["status"] == "success"
    assert len(result["data"]) == 5


def test_list_bookings_by_status():
    result = call(list_bookings, status=" Підтверджено ")
    ids = [b["booking_id"] for b in result["data"]]
    assert ids == [ID_FREE, ID_PENALTY, ID_TODAY]


def test_list_bookings_adds_check_out():
    booking = call(list_bookings, status="підтверджено")["data"][0]
    assert booking["check_in"] == days_from_today(10)
    assert booking["check_out"] == days_from_today(12)


def test_availability_price_without_extras():
    result = call(
        check_availability,
        room_type="стандарт",
        check_in=days_from_today(30),
        nights=2,
        guests=2,
    )
    assert result["data"]["price_per_night_uah"] == 1800
    assert result["data"]["total_price_uah"] == 3600
    assert result["data"]["available_rooms"] == 10


def test_availability_price_with_breakfast_and_discount():
    result = call(
        check_availability,
        room_type="стандарт",
        check_in=days_from_today(30),
        nights=7,
        guests=2,
        breakfast=True,
    )
    # (1800 * 7 + 350 * 2 * 7) - 10% = 15750
    assert result["data"]["total_price_uah"] == 15750


def test_availability_counts_busy_rooms():
    # один люкс займає інший гість, другий - бронювання ID_PENALTY
    assert (
        call(check_availability, **lux_soon())["data"]["available_rooms"] == 0
    )
    # бронювання ID_FREE займає один стандарт із десяти
    result = call(
        check_availability,
        room_type="стандарт",
        check_in=days_from_today(10),
        nights=1,
        guests=1,
    )
    assert result["data"]["available_rooms"] == 9


def test_availability_rejects_too_many_guests():
    result = call(
        check_availability,
        room_type="стандарт",
        check_in=days_from_today(30),
        nights=1,
        guests=3,
    )
    assert result["status"] == "error"
    assert "не більше 2 гостей" in result["error"]


def test_refund_is_full_three_days_before():
    result = call(calculate_refund, booking_id=ID_FREE)
    assert result["data"]["penalty_uah"] == 0
    assert result["data"]["refund_uah"] == 3600


def test_refund_keeps_first_night():
    result = call(calculate_refund, booking_id=ID_PENALTY)
    # сплачено (4200 + 350 * 2) * 3 = 14700, перша ніч - 4900
    assert result["data"]["paid_uah"] == 14700
    assert result["data"]["penalty_uah"] == 4900
    assert result["data"]["refund_uah"] == 9800


def test_refund_is_zero_on_check_in_day():
    result = call(calculate_refund, booking_id=ID_TODAY)
    assert result["data"]["days_before_check_in"] == 0
    assert result["data"]["refund_uah"] == 0


def test_refund_booking_not_found():
    result = call(calculate_refund, booking_id="HB-999999")
    assert result["status"] == "error"
    assert "не знайдено" in result["error"]


def test_refund_only_for_confirmed_booking():
    result = call(calculate_refund, booking_id=ID_COMPLETED)
    assert result["status"] == "error"
    assert "завершено" in result["error"]


def test_book_room_creates_booking():
    params = {
        "room_type": "комфорт",
        "check_in": days_from_today(30),
        "nights": 2,
        "guests": 3,
        "breakfast": True,
    }
    before = call(check_availability, **params)["data"]
    result = call(book_room, **params)

    assert result["status"] == "success"
    booking = result["data"]
    assert booking["booking_id"] == "HB-900006"
    assert booking["status"] == Status.CONFIRMED
    assert booking["paid_uah"] == before["total_price_uah"]

    all_ids = [b["booking_id"] for b in call(list_bookings)["data"]]
    assert "HB-900006" in all_ids
    after = call(check_availability, **params)["data"]
    assert after["available_rooms"] == before["available_rooms"] - 1


def test_book_room_fails_without_free_rooms():
    result = call(book_room, **lux_soon())
    assert result["status"] == "error"
    assert "Немає вільних номерів" in result["error"]
    assert len(call(list_bookings)["data"]) == 5


def test_book_room_rejects_too_many_guests():
    result = call(book_room, **lux_soon(room_type="комфорт", guests=4))
    assert result["status"] == "error"
    assert "не більше 3 гостей" in result["error"]


def test_cancel_booking_changes_status_and_frees_room():
    assert (
        call(check_availability, **lux_soon())["data"]["available_rooms"] == 0
    )

    result = call(cancel_booking, booking_id=ID_PENALTY)
    assert result["status"] == "success"
    assert result["data"]["status"] == Status.CANCELLED
    assert result["data"]["penalty_uah"] == 4900
    assert result["data"]["refund_uah"] == 9800

    cancelled = call(list_bookings, status="скасовано")["data"]
    assert ID_PENALTY in [b["booking_id"] for b in cancelled]
    assert (
        call(check_availability, **lux_soon())["data"]["available_rooms"] == 1
    )


def test_cancel_booking_twice_fails():
    call(cancel_booking, booking_id=ID_FREE)
    result = call(cancel_booking, booking_id=ID_FREE)
    assert result["status"] == "error"
    assert "скасувати його не можна" in result["error"]


@pytest.mark.parametrize("booking_id", [ID_COMPLETED, ID_CANCELLED])
def test_cancel_booking_only_for_confirmed(booking_id):
    assert call(cancel_booking, booking_id=booking_id)["status"] == "error"


def test_cancel_booking_not_found():
    result = call(cancel_booking, booking_id="HB-999999")
    assert "не знайдено" in result["error"]
