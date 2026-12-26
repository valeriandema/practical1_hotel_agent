"""Інструменти асистента гостя готелю.

Читання: list_bookings, check_availability, calculate_refund.
Ризикові (змінюють дані й гроші): book_room, cancel_booking.

Кожен інструмент повертає JSON-рядок {"status": "success", "data": ...}
або {"status": "error", "error": "..."}; так само повертається і помилка
валідації аргументів.
"""

import json
from datetime import date

from langchain_core.tools import tool
from pydantic import ValidationError

from domain.hotel import (
    ROOMS,
    RoomType,
    Status,
    booking_view,
    capacity_error,
    check_out_date,
    create_booking,
    find_booking,
    find_bookings,
    free_rooms,
    refund_amounts,
    stay_price,
)
from domain.schemas import (
    AvailabilityInput,
    BookRoomInput,
    CancelBookingInput,
    ListBookingsInput,
    RefundInput,
)


def ok(data) -> str:
    """Успішний результат інструмента у стандартному JSON-форматі."""
    return json.dumps({"status": "success", "data": data}, ensure_ascii=False)


def fail(error: str) -> str:
    """Помилка інструмента у стандартному JSON-форматі."""
    return json.dumps({"status": "error", "error": error}, ensure_ascii=False)


def validation_error(error: ValidationError) -> str:
    """Помилка валідації Pydantic як JSON: назва поля і пояснення."""
    problems = []
    for item in error.errors():
        field = ".".join(str(part) for part in item["loc"])
        message = item["msg"].removeprefix("Value error, ")
        problems.append(f"{field}: {message}")
    return fail("Помилка валідації: " + "; ".join(problems))


@tool(args_schema=ListBookingsInput)
def list_bookings(status: Status | None = None) -> str:
    """Отримати список бронювань гостя: усі або з певним статусом.

    Використовуй, коли гість питає про свої бронювання: які вони є,
    коли заїзд, який номер, скільки сплачено. Без статусу повертає
    всі бронювання - так можна знайти одне бронювання за його номером.
    Не використовуй для суми повернення (це calculate_refund) і для
    пошуку вільних номерів (це check_availability).

    Args:
        status: 'підтверджено', 'завершено' або 'скасовано'; не
            вказуй, щоб отримати всі бронювання.

    Returns:
        JSON-рядок {"status": "success", "data": [...]}. Для кожного
        бронювання: booking_id, room_type, check_in, check_out,
        nights, guests, breakfast, status, paid_uah. Порожній список,
        якщо таких бронювань немає.

    Приклад: list_bookings(status='підтверджено')
    """
    return ok([booking_view(b) for b in find_bookings(status)])


@tool(args_schema=AvailabilityInput)
def check_availability(
    room_type: RoomType,
    check_in: date,
    nights: int,
    guests: int,
    breakfast: bool = False,
) -> str:
    """Перевірити вільні номери і вартість проживання на вказані дати.

    Використовуй, коли питають, чи є вільні номери, або скільки
    коштує проживання. Ціна залежить від типу номера, кількості
    ночей, сніданку і знижки за тривале проживання, тому не називай
    її без виклику інструмента. Якщо тип номера не названо, виклич
    інструмент окремо для кожного типу. Обов'язково викликай перед
    book_room з тими самими параметрами.

    Args:
        room_type: 'стандарт', 'комфорт' або 'люкс'.
        check_in: Дата заїзду у форматі РРРР-ММ-ДД, не в минулому.
        nights: Кількість ночей, від 1 до 30.
        guests: Кількість гостей, від 1 до 4.
        breakfast: Чи потрібен сніданок.

    Returns:
        JSON-рядок {"status": "success", "data": {...}} з полями
        room_type, check_in, check_out, nights, guests, breakfast,
        available_rooms (скільки номерів вільні на весь період),
        price_per_night_uah і total_price_uah (усього до сплати).
        {"status": "error", "error": "..."}, якщо гостей більше, ніж
        вміщує номер.

    Приклад: check_availability(room_type='люкс', check_in='2027-01-15',
    nights=2, guests=2, breakfast=True)
    """
    error = capacity_error(room_type, guests)
    if error:
        return fail(error)
    return ok(
        {
            "room_type": room_type,
            "check_in": check_in.isoformat(),
            "check_out": check_out_date(check_in.isoformat(), nights),
            "nights": nights,
            "guests": guests,
            "breakfast": breakfast,
            "available_rooms": free_rooms(room_type, check_in, nights),
            "price_per_night_uah": ROOMS[room_type]["price_uah"],
            "total_price_uah": stay_price(
                room_type, nights, guests, breakfast
            ),
        }
    )


@tool(args_schema=RefundInput)
def calculate_refund(booking_id: str) -> str:
    """Порахувати суму повернення, якщо скасувати бронювання сьогодні.

    Використовуй, коли питають, скільки грошей повернуть за
    скасування або який буде штраф. Сума залежить від того, скільки
    днів лишилось до заїзду, тому не рахуй її самостійно за датами.
    Інструмент нічого не скасовує. Для кількох бронювань виклич
    його окремо для кожного номера.

    Args:
        booking_id: Номер бронювання у форматі HB-XXXXXX.

    Returns:
        JSON-рядок {"status": "success", "data": {...}} з полями
        booking_id, room_type, check_in, days_before_check_in,
        paid_uah (сплачено), penalty_uah (штраф), refund_uah (сума
        повернення) і rule (яке правило застосовано).
        {"status": "error", "error": "..."}, якщо бронювання немає
        або воно вже завершене чи скасоване.

    Приклад: calculate_refund(booking_id='HB-100002')
    """
    booking = find_booking(booking_id)
    if booking is None:
        return fail(f"Бронювання {booking_id} не знайдено")
    if booking["status"] != Status.CONFIRMED:
        return fail(
            f"Бронювання {booking_id} має статус '{booking['status']}', "
            "повернення для нього не рахується"
        )
    return ok(
        {
            "booking_id": booking_id,
            "room_type": booking["room_type"],
            "check_in": booking["check_in"],
            **refund_amounts(booking),
        }
    )


@tool(args_schema=BookRoomInput)
def book_room(
    room_type: RoomType,
    check_in: date,
    nights: int,
    guests: int,
    breakfast: bool = False,
) -> str:
    """Створити нове бронювання номера (РИЗИКОВА ДІЯ).

    З картки гостя одразу списується повна вартість проживання,
    тому дія виконується лише після підтвердження людиною.
    Використовуй, тільки коли гість прямо просить забронювати номер
    і назвав тип номера, дату заїзду, кількість ночей і гостей.
    Перед цим обов'язково виклич check_availability з тими самими
    параметрами. Не використовуй, щоб дізнатися ціну чи наявність.

    Args:
        room_type: 'стандарт', 'комфорт' або 'люкс'.
        check_in: Дата заїзду у форматі РРРР-ММ-ДД, не в минулому.
        nights: Кількість ночей, від 1 до 30.
        guests: Кількість гостей, від 1 до 4.
        breakfast: Чи потрібен сніданок.

    Returns:
        JSON-рядок {"status": "success", "data": {...}} з даними
        нового бронювання: booking_id, room_type, check_in, check_out,
        nights, guests, breakfast, status, paid_uah (списана сума).
        {"status": "error", "error": "..."}, якщо на ці дати немає
        вільних номерів або гостей більше, ніж вміщує номер.

    Приклад: book_room(room_type='комфорт', check_in='2027-01-15',
    nights=2, guests=2, breakfast=False)
    """
    error = capacity_error(room_type, guests)
    if error:
        return fail(error)
    if free_rooms(room_type, check_in, nights) == 0:
        return fail(
            f"Немає вільних номерів типу '{room_type}' "
            f"з {check_in} на {nights} ноч."
        )
    booking = create_booking(
        room_type, check_in.isoformat(), nights, guests, breakfast
    )
    return ok(booking_view(booking))


@tool(args_schema=CancelBookingInput)
def cancel_booking(booking_id: str) -> str:
    """Скасувати бронювання гостя (РИЗИКОВА ДІЯ).

    Скасування незворотне, і за нього може бути утримано штраф, тому
    дія виконується лише після підтвердження людиною. Використовуй,
    тільки коли гість прямо просить скасувати бронювання і назвав
    його номер. Не використовуй, щоб дізнатися суму повернення
    (це calculate_refund) чи правила скасування (це search_knowledge).

    Args:
        booking_id: Номер бронювання у форматі HB-XXXXXX.

    Returns:
        JSON-рядок {"status": "success", "data": {...}} з полями
        booking_id, status ('скасовано'), paid_uah, penalty_uah
        (утриманий штраф), refund_uah (сума, яку буде повернено)
        і rule (яке правило застосовано).
        {"status": "error", "error": "..."}, якщо бронювання немає
        або воно вже завершене чи скасоване.

    Приклад: cancel_booking(booking_id='HB-100002')
    """
    booking = find_booking(booking_id)
    if booking is None:
        return fail(f"Бронювання {booking_id} не знайдено")
    if booking["status"] != Status.CONFIRMED:
        return fail(
            f"Бронювання {booking_id} має статус '{booking['status']}', "
            "скасувати його не можна"
        )
    amounts = refund_amounts(booking)
    booking["status"] = Status.CANCELLED
    return ok(
        {"booking_id": booking_id, "status": booking["status"], **amounts}
    )


READ_TOOLS = [list_bookings, check_availability, calculate_refund]
# ризикові інструменти виконуються лише після підтвердження людиною
RISKY_TOOLS = [book_room, cancel_booking]
TOOLS = READ_TOOLS + RISKY_TOOLS
RISKY_TOOL_NAMES = {t.name for t in RISKY_TOOLS}

# некоректні аргументи не кидають виняток, а повертають JSON з помилкою
for domain_tool in TOOLS:
    domain_tool.handle_validation_error = validation_error
