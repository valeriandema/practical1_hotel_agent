"""Демонстрація інструментів без LLM: успішні виклики і помилки.

Запуск: python -m demo.demo_tools
"""

import json

from domain.hotel import days_from_today
from domain.tools import (
    book_room,
    calculate_refund,
    cancel_booking,
    check_availability,
    list_bookings,
)

if __name__ == "__main__":
    # Демонстрація: успішні виклики, помилки домену і відхилені аргументи
    soon = days_from_today(2)
    later = days_from_today(20)
    calls = [
        (list_bookings, {"status": "підтверджено"}),
        (list_bookings, {"status": "загублено"}),
        (
            check_availability,
            {"room_type": "Люкс", "check_in": soon, "nights": 3, "guests": 2},
        ),
        (
            check_availability,
            {
                "room_type": "стандарт",
                "check_in": later,
                "nights": 7,
                "guests": 2,
                "breakfast": True,
            },
        ),
        (
            check_availability,
            {
                "room_type": "стандарт",
                "check_in": later,
                "nights": 2,
                "guests": 3,
            },
        ),
        (
            check_availability,
            {
                "room_type": "люкс",
                "check_in": "15.01.2027",
                "nights": 2,
                "guests": 2,
            },
        ),
        (
            check_availability,
            {
                "room_type": "люкс",
                "check_in": later,
                "nights": 45,
                "guests": 2,
            },
        ),
        (calculate_refund, {"booking_id": "hb 100002"}),
        (calculate_refund, {"booking_id": "HB-100004"}),
        (calculate_refund, {"booking_id": "HB-12"}),
        (
            book_room,
            {"room_type": "люкс", "check_in": soon, "nights": 3, "guests": 2},
        ),
        (
            book_room,
            {
                "room_type": "комфорт",
                "check_in": later,
                "nights": 2,
                "guests": 2,
            },
        ),
        (cancel_booking, {"booking_id": "HB-100002"}),
        (cancel_booking, {"booking_id": "HB-100002"}),
        (
            check_availability,
            {"room_type": "люкс", "check_in": soon, "nights": 3, "guests": 2},
        ),
    ]
    for t, args in calls:
        result = t.invoke(args)
        label = "OK" if json.loads(result)["status"] == "success" else "ERROR"
        print(f"[{label}] {t.name}({args})\n    -> {result}\n")
