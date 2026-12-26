"""Спільні налаштування pytest: тестові дані готелю.

Тести працюють на власному наборі бронювань, а не на mock-даних із
hotel.py, і не звертаються ні до LLM, ні до мережі.
"""

import pytest
from domain import hotel
from domain.hotel import RoomType, Status, days_from_today, make_booking

ID_FREE = "HB-900001"  # до заїзду 10 днів: скасування безкоштовне
ID_PENALTY = "HB-900002"  # до заїзду 2 дні: штраф - перша ніч
ID_TODAY = "HB-900003"  # заїзд сьогодні: кошти не повертаються
ID_COMPLETED = "HB-900004"
ID_CANCELLED = "HB-900005"


def make_test_bookings() -> list[dict]:
    """Бронювання гостя для тестів: по одному на кожен випадок."""
    standard, comfort, lux = RoomType.STANDARD, RoomType.COMFORT, RoomType.LUX
    return [
        make_booking(ID_FREE, standard, days_from_today(10), 2, 2, False),
        make_booking(ID_PENALTY, lux, days_from_today(2), 3, 2, True),
        make_booking(ID_TODAY, comfort, days_from_today(0), 1, 1, False),
        make_booking(
            ID_COMPLETED,
            standard,
            days_from_today(-20),
            2,
            1,
            False,
            Status.COMPLETED,
        ),
        make_booking(
            ID_CANCELLED,
            comfort,
            days_from_today(15),
            4,
            3,
            False,
            Status.CANCELLED,
        ),
    ]


def make_test_other_guests() -> list[dict]:
    """Інші гості займають один із двох люксів на найближчий тиждень."""
    return [
        {
            "room_type": RoomType.LUX,
            "check_in": days_from_today(1),
            "nights": 6,
            "rooms": 1,
        }
    ]


@pytest.fixture(autouse=True)
def hotel_data(monkeypatch):
    """Свіжі тестові дані перед кожним тестом: інструменти їх змінюють."""
    monkeypatch.setattr(hotel, "BOOKINGS", make_test_bookings())
    monkeypatch.setattr(hotel, "OTHER_GUESTS", make_test_other_guests())
