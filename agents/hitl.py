"""Human-in-the-loop: ризикову дію агента підтверджує або відхиляє людина.

Граф зупиняється перед вузлом risky_tools (interrupt_before), а стан
паузи зберігає checkpointer, тому рішення можна ухвалити будь-коли.
Рішення приймають approve() і reject() із session.py.
"""

from langchain_core.messages import ToolMessage
from pydantic import ValidationError

from agents.logger import logger
from agents.react_agent import make_config, pending_calls
from domain.hotel import Status, find_booking, refund_amounts, stay_price
from domain.schemas import BookRoomInput, CancelBookingInput
from domain.tools import fail


def find_paused(snapshot):
    """У знімку стану шукає граф, що чекає перед risky_tools."""
    while snapshot and "risky_tools" not in snapshot.next:
        # у Plan-and-Execute на паузі стоїть ReAct усередині executor
        nested = [task.state for task in snapshot.tasks if task.state]
        snapshot = nested[0] if nested else None
    return snapshot


def paused_snapshot(app, thread_id: str):
    """Знімок графа, що чекає перед risky_tools: сам граф або його підграф."""
    config = make_config(thread_id)
    return find_paused(app.get_state(config, subgraphs=True))


def waiting_calls(app, thread_id: str) -> list[dict]:
    """Ризикові виклики сесії, які чекають на рішення людини."""
    snapshot = paused_snapshot(app, thread_id)
    return pending_calls(snapshot.values["messages"]) if snapshot else []


def describe_call(call: dict) -> str:
    """Текст для людини: що зробить ризикова дія і скільки це коштує."""
    name, args = call["name"], call["args"]
    try:
        if name == "cancel_booking":
            booking = find_booking(CancelBookingInput(**args).booking_id)
            if booking and booking["status"] == Status.CONFIRMED:
                amounts = refund_amounts(booking)
                return (
                    f"Скасувати бронювання {booking['booking_id']} "
                    f"({booking['room_type']}, заїзд {booking['check_in']}): "
                    f"штраф {amounts['penalty_uah']} грн, "
                    f"повернення {amounts['refund_uah']} грн"
                )
        if name == "book_room":
            stay = BookRoomInput(**args)
            price = stay_price(
                stay.room_type, stay.nights, stay.guests, stay.breakfast
            )
            breakfast = ", зі сніданком" if stay.breakfast else ""
            return (
                f"Забронювати номер '{stay.room_type}' з {stay.check_in} "
                f"на {stay.nights} ноч., гостей: {stay.guests}{breakfast}: "
                f"з картки буде списано {price} грн"
            )
    except ValidationError:
        pass  # некоректні аргументи: помилку поверне сам інструмент
    return f"{name}({args})"


def record_decision(app, thread_id: str, decision: str) -> list[dict]:
    """Записує рішення людини в траєкторію; повертає дії, що його чекали."""
    calls = waiting_calls(app, thread_id)
    if not calls:
        raise RuntimeError(
            f"У сесії {thread_id} немає дій, що чекають рішення"
        )
    asked = "; ".join(describe_call(call) for call in calls)
    logger.log_step(thread_id, "human_review", asked, decision, calls)
    return calls


def refuse_calls(app, thread_id: str, reason: str) -> None:
    """Замість результату ризикових дій записує моделі відмову людини."""
    calls = record_decision(app, thread_id, f"відхилено: {reason}")
    refusal = fail(f"Дію відхилено людиною. Причина: {reason}")
    messages = [
        ToolMessage(content=refusal, tool_call_id=c["id"], name=c["name"])
        for c in calls
    ]
    # вузол risky_tools вважається виконаним: граф іде далі до agent
    config = paused_snapshot(app, thread_id).config
    app.update_state(config, {"messages": messages}, as_node="risky_tools")
