"""Pydantic-схеми параметрів інструментів із перевірками field_validator."""

import re
from datetime import date, datetime, timedelta

from pydantic import BaseModel, Field, field_validator

from domain.hotel import BREAKFAST_PRICE, RoomType, Status

MAX_NIGHTS = 30
MAX_GUESTS = 4
MAX_DAYS_AHEAD = 365  # бронювати можна не більше ніж на рік наперед
BOOKING_ID_ERROR = (
    "Номер бронювання має формат HB-XXXXXX (HB і 6 цифр), напр. 'HB-100002'"
)
DATE_ERROR = "Дата заїзду має бути у форматі РРРР-ММ-ДД, напр. '2027-01-15'"


def clean_booking_id(v: str) -> str:
    """Приводить номер до вигляду HB-XXXXXX: 'hb 100002' -> 'HB-100002'."""
    v = str(v).replace(" ", "").replace("-", "").upper()
    if not re.fullmatch(r"HB\d{6}", v):
        raise ValueError(BOOKING_ID_ERROR)
    return f"HB-{v[2:]}"


def clean_room_type(v: str) -> str:
    """Перевіряє, що такий тип номера існує; регістр літер не важливий."""
    v = str(v).strip().lower()
    if v not in list(RoomType):
        allowed = ", ".join(RoomType)
        raise ValueError(f"Невідомий тип номера '{v}'. Доступні: {allowed}")
    return v


def clean_check_in(v) -> date:
    """Дата заїзду: РРРР-ММ-ДД, не в минулому і не далі ніж за рік."""
    if isinstance(v, datetime):
        v = v.date()
    if not isinstance(v, date):
        try:
            v = date.fromisoformat(str(v).strip())
        except ValueError:
            raise ValueError(DATE_ERROR) from None
    today = date.today()
    if v < today:
        raise ValueError(f"Дата заїзду {v} уже минула (сьогодні {today})")
    if v > today + timedelta(days=MAX_DAYS_AHEAD):
        raise ValueError("Бронювати можна не більше ніж на рік наперед")
    return v


class ListBookingsInput(BaseModel):
    """Параметри для отримання списку бронювань."""

    status: Status | None = Field(
        default=None,
        description=(
            "Статус: 'підтверджено', 'завершено' або 'скасовано'. "
            "Не вказуй, щоб отримати всі бронювання"
        ),
    )

    # mode="before": рядок нормалізується до перетворення на Status
    @field_validator("status", mode="before")
    @classmethod
    def status_is_known(cls, v):
        """Перевіряє, що такий статус існує; регістр літер не важливий."""
        if v is None:
            return None
        v = str(v).strip().lower()
        if v not in list(Status):
            allowed = ", ".join(Status)
            raise ValueError(f"Невідомий статус '{v}'. Доступні: {allowed}")
        return v


class StayInput(BaseModel):
    """Параметри проживання: спільні для пошуку номера і бронювання."""

    room_type: RoomType = Field(
        description="Тип номера: 'стандарт', 'комфорт' або 'люкс'"
    )
    check_in: date = Field(
        description="Дата заїзду у форматі РРРР-ММ-ДД, не в минулому"
    )
    nights: int = Field(
        description=f"Кількість ночей: ціле число від 1 до {MAX_NIGHTS}"
    )
    guests: int = Field(
        description=f"Кількість гостей: ціле число від 1 до {MAX_GUESTS}"
    )
    breakfast: bool = Field(
        default=False,
        description=(
            f"Чи потрібен сніданок ({BREAKFAST_PRICE} грн за гостя за ніч)"
        ),
    )

    # mode="before": рядок нормалізується до перетворення на RoomType
    @field_validator("room_type", mode="before")
    @classmethod
    def room_type_is_known(cls, v: str) -> str:
        """Перевіряє, що такий тип номера існує."""
        return clean_room_type(v)

    @field_validator("check_in", mode="before")
    @classmethod
    def check_in_is_valid(cls, v) -> date:
        """Перевіряє формат дати заїзду і те, що вона не в минулому."""
        return clean_check_in(v)

    @field_validator("nights")
    @classmethod
    def nights_in_range(cls, v: int) -> int:
        """Перевіряє, що кількість ночей від 1 до 30."""
        if not 1 <= v <= MAX_NIGHTS:
            raise ValueError(f"Кількість ночей має бути від 1 до {MAX_NIGHTS}")
        return v

    @field_validator("guests")
    @classmethod
    def guests_in_range(cls, v: int) -> int:
        """Перевіряє, що кількість гостей від 1 до 4."""
        if not 1 <= v <= MAX_GUESTS:
            raise ValueError(
                f"Кількість гостей має бути від 1 до {MAX_GUESTS}"
            )
        return v


class AvailabilityInput(StayInput):
    """Параметри для перевірки вільних номерів і вартості проживання."""


class BookRoomInput(StayInput):
    """Параметри для створення нового бронювання."""


class BookingIdInput(BaseModel):
    """Номер бронювання: спільний параметр для повернення і скасування."""

    booking_id: str = Field(
        description="Номер бронювання у форматі HB-XXXXXX, напр. 'HB-100002'"
    )

    @field_validator("booking_id")
    @classmethod
    def booking_id_is_valid(cls, v: str) -> str:
        """Перевіряє, що номер бронювання має формат HB і 6 цифр."""
        return clean_booking_id(v)


class RefundInput(BookingIdInput):
    """Параметри для розрахунку суми повернення."""


class CancelBookingInput(BookingIdInput):
    """Параметри для скасування бронювання."""
