"""Дані та правила готелю: номерний фонд, бронювання, розрахунки.

Mock-дані замість справжньої системи бронювання; LLM тут немає.
"""

from datetime import date, timedelta
from enum import StrEnum

FREE_CANCEL_DAYS = 3  # скасування безкоштовне, якщо до заїзду 3+ дні
BREAKFAST_PRICE = 350  # грн за гостя за ніч
LONG_STAY_NIGHTS = 7  # від 7 ночей діє знижка
LONG_STAY_DISCOUNT = 10  # відсотків


class Status(StrEnum):
    """Можливі статуси бронювання."""

    CONFIRMED = "підтверджено"
    COMPLETED = "завершено"
    CANCELLED = "скасовано"


class RoomType(StrEnum):
    """Типи номерів у готелі."""

    STANDARD = "стандарт"
    COMFORT = "комфорт"
    LUX = "люкс"


# Номерний фонд: скільки номерів кожного типу, місткість і ціна за ніч
ROOMS = {
    RoomType.STANDARD: {"total": 10, "capacity": 2, "price_uah": 1800},
    RoomType.COMFORT: {"total": 6, "capacity": 3, "price_uah": 2600},
    RoomType.LUX: {"total": 2, "capacity": 4, "price_uah": 4200},
}


def days_from_today(days: int) -> str:
    """Повертає дату через вказану кількість днів (формат ISO)."""
    return (date.today() + timedelta(days=days)).isoformat()


def stay_price(
    room_type: RoomType, nights: int, guests: int, breakfast: bool
) -> int:
    """Вартість проживання в гривнях: номер, сніданок, знижка від 7 ночей."""
    price = ROOMS[room_type]["price_uah"] * nights
    if breakfast:
        price += BREAKFAST_PRICE * guests * nights
    if nights >= LONG_STAY_NIGHTS:
        price -= price * LONG_STAY_DISCOUNT // 100
    return price


def make_booking(
    booking_id: str,
    room_type: RoomType,
    check_in: str,
    nights: int,
    guests: int,
    breakfast: bool,
    status: Status = Status.CONFIRMED,
) -> dict:
    """Збирає запис бронювання; сплачена сума рахується за тарифом."""
    return {
        "booking_id": booking_id,
        "room_type": room_type,
        "check_in": check_in,
        "nights": nights,
        "guests": guests,
        "breakfast": breakfast,
        "status": status,
        "paid_uah": stay_price(room_type, nights, guests, breakfast),
    }


def initial_bookings() -> list[dict]:
    """Mock-бронювання гостя; дати від сьогодні, щоб не застарівали."""
    standard, comfort, lux = RoomType.STANDARD, RoomType.COMFORT, RoomType.LUX
    return [
        make_booking("HB-100001", standard, days_from_today(10), 2, 2, False),
        make_booking("HB-100002", lux, days_from_today(2), 3, 2, True),
        make_booking("HB-100003", comfort, days_from_today(0), 1, 1, False),
        make_booking(
            "HB-100004",
            standard,
            days_from_today(-20),
            2,
            1,
            True,
            Status.COMPLETED,
        ),
        make_booking(
            "HB-100005",
            comfort,
            days_from_today(15),
            4,
            3,
            False,
            Status.CANCELLED,
        ),
    ]


# Mock-дані замість справжньої системи бронювання готелю
BOOKINGS = initial_bookings()

# Номери, зайняті іншими гостями: тип, заїзд, ночей, скільки номерів
OTHER_GUESTS = [
    {
        "room_type": RoomType.LUX,
        "check_in": days_from_today(1),
        "nights": 6,
        "rooms": 1,
    },
    {
        "room_type": RoomType.COMFORT,
        "check_in": days_from_today(0),
        "nights": 2,
        "rooms": 5,
    },
    {
        "room_type": RoomType.STANDARD,
        "check_in": days_from_today(9),
        "nights": 4,
        "rooms": 4,
    },
]


def reset_data() -> None:
    """Повертає бронювання гостя до початкового стану (для демонстрацій)."""
    BOOKINGS[:] = initial_bookings()


def find_booking(booking_id: str) -> dict | None:
    """Шукає бронювання за номером; повертає None, якщо такого немає."""
    return next((b for b in BOOKINGS if b["booking_id"] == booking_id), None)


def find_bookings(status: Status | None = None) -> list[dict]:
    """Повертає бронювання гостя: усі або лише з указаним статусом."""
    return [b for b in BOOKINGS if status is None or b["status"] == status]


def check_out_date(check_in: str, nights: int) -> str:
    """Повертає дату виїзду (формат ISO) за датою заїзду і кількістю ночей."""
    return (date.fromisoformat(check_in) + timedelta(days=nights)).isoformat()


def booking_view(booking: dict) -> dict:
    """Дані бронювання для відповіді інструмента: додає дату виїзду."""
    return {
        "booking_id": booking["booking_id"],
        "room_type": booking["room_type"],
        "check_in": booking["check_in"],
        "check_out": check_out_date(booking["check_in"], booking["nights"]),
        "nights": booking["nights"],
        "guests": booking["guests"],
        "breakfast": booking["breakfast"],
        "status": booking["status"],
        "paid_uah": booking["paid_uah"],
    }


def occupies(stay: dict, day: date) -> bool:
    """Чи зайнятий номер у ніч, що починається в день day."""
    start = date.fromisoformat(stay["check_in"])
    return start <= day < start + timedelta(days=stay["nights"])


def busy_rooms(room_type: RoomType, day: date) -> int:
    """Скільки номерів цього типу зайнято в ніч із дня day."""
    busy = 0
    for stay in OTHER_GUESTS:
        if stay["room_type"] == room_type and occupies(stay, day):
            busy += stay["rooms"]
    for booking in BOOKINGS:
        if (
            booking["status"] == Status.CONFIRMED
            and booking["room_type"] == room_type
            and occupies(booking, day)
        ):
            busy += 1
    return busy


def free_rooms(room_type: RoomType, check_in: date, nights: int) -> int:
    """Скільки номерів цього типу вільні на весь період."""
    # номер має бути вільним кожної ночі: береться найзайнятіша ніч
    most_busy = max(
        busy_rooms(room_type, check_in + timedelta(days=i))
        for i in range(nights)
    )
    return max(0, ROOMS[room_type]["total"] - most_busy)


def refund_amounts(booking: dict) -> dict:
    """Штраф і сума повернення, якщо скасувати бронювання сьогодні."""
    paid = booking["paid_uah"]
    days_before = (date.fromisoformat(booking["check_in"]) - date.today()).days
    if days_before >= FREE_CANCEL_DAYS:
        penalty = 0
        rule = "безкоштовне скасування: до заїзду 3 дні або більше"
    elif days_before >= 1:
        first_night = stay_price(
            booking["room_type"], 1, booking["guests"], booking["breakfast"]
        )
        penalty = min(paid, first_night)
        rule = "до заїзду 1-2 дні: утримується вартість першої ночі"
    else:
        penalty = paid
        rule = "день заїзду або пізніше: кошти не повертаються"
    return {
        "days_before_check_in": days_before,
        "paid_uah": paid,
        "penalty_uah": penalty,
        "refund_uah": paid - penalty,
        "rule": rule,
    }


def next_booking_id() -> str:
    """Генерує номер для нового бронювання: наступний після найбільшого."""
    numbers = [int(b["booking_id"].split("-")[1]) for b in BOOKINGS]
    return f"HB-{max(numbers, default=100000) + 1}"


def create_booking(
    room_type: RoomType,
    check_in: str,
    nights: int,
    guests: int,
    breakfast: bool,
) -> dict:
    """Створює підтверджене бронювання з новим номером і зберігає його."""
    booking = make_booking(
        next_booking_id(), room_type, check_in, nights, guests, breakfast
    )
    BOOKINGS.append(booking)
    return booking


def capacity_error(room_type: RoomType, guests: int) -> str:
    """Повертає текст помилки, якщо гостей більше, ніж вміщує номер."""
    capacity = ROOMS[room_type]["capacity"]
    if guests > capacity:
        return f"У номері '{room_type}' вміщується не більше {capacity} гостей"
    return ""
