"""Тести human-in-the-loop на скриптованій моделі, без звернень до OpenAI.

Ризикові інструменти справжні, дані для них підставляє conftest.py.
Запуск: pytest tests/test_hitl.py -v
"""

import pytest
from langchain_core.messages import ToolMessage

from agents.hitl import describe_call, waiting_calls
from agents.logger import logger
from agents.react_agent import build_react_agent, make_config
from agents.session import approve, ask, reject
from config import get_checkpointer
from conftest import ID_FREE, ID_PENALTY
from domain import hotel
from domain.hotel import Status, days_from_today
from fake_llm import ScriptedLLM, ai, tool_call, tool_results

THREAD = "guest-1"


def start(responses: list):
    """Запускає агента зі скриптованою моделлю до відповіді або паузи."""
    llm = ScriptedLLM(responses)
    app = build_react_agent(llm)
    return llm, app, ask(app, "Прохання гостя", THREAD)


def cancel(booking_id: str = ID_PENALTY):
    """Відповідь моделі з викликом cancel_booking."""
    return ai("", tool_call("cancel_booking", booking_id=booking_id))


def stay(**changes) -> dict:
    """Комфорт на двох через 30 днів: вільні всі шість номерів."""
    params = {
        "room_type": "комфорт",
        "check_in": days_from_today(30),
        "nights": 2,
        "guests": 2,
    }
    return {**params, **changes}


def status_of(booking_id: str) -> str:
    """Статус бронювання в даних готелю."""
    return hotel.find_booking(booking_id)["status"]


def test_graph_pauses_only_before_risky_tools():
    app = build_react_agent(ScriptedLLM([]))
    assert app.interrupt_before_nodes == ["risky_tools"]
    edges = {(edge.source, edge.target) for edge in app.get_graph().edges}
    assert ("agent", "risky_tools") in edges
    assert ("tools", "risky_tools") in edges
    assert ("risky_tools", "agent") in edges


def test_risky_call_waits_for_human():
    _, app, result = start([cancel()])
    # дію не виконано: бронювання досі підтверджене
    assert status_of(ID_PENALTY) == Status.CONFIRMED
    assert tool_results(result) == []
    [call] = waiting_calls(app, THREAD)
    assert call["name"] == "cancel_booking"
    assert app.get_state(make_config(THREAD)).next == ("risky_tools",)


def test_read_tools_run_without_approval():
    _, app, result = start([ai("", tool_call("list_bookings")), ai("Готово.")])
    assert waiting_calls(app, THREAD) == []
    assert result["messages"][-1].content == "Готово."


def test_approve_executes_the_action():
    logger.clear()
    _, app, _ = start([cancel(), ai("Бронювання скасовано.")])
    result = approve(app, THREAD)

    assert status_of(ID_PENALTY) == Status.CANCELLED
    [cancelled] = tool_results(result)
    assert cancelled["data"]["penalty_uah"] == 4900
    assert result["messages"][-1].content == "Бронювання скасовано."
    assert result["step_count"] == 2
    assert waiting_calls(app, THREAD) == []
    nodes = [step["node"] for step in logger.runs[0]["trajectory"]]
    assert nodes == ["agent", "human_review", "risky_tools", "agent"]


def test_reject_does_not_execute_the_action():
    logger.clear()
    llm, app, _ = start([cancel(), ai("Скасування не підтверджено.")])
    result = reject(app, THREAD, "гість передумав")

    assert status_of(ID_PENALTY) == Status.CONFIRMED
    [refusal] = tool_results(result)
    assert refusal["status"] == "error"
    assert "відхилено людиною" in refusal["error"]
    assert "гість передумав" in refusal["error"]
    # модель отримала відмову як результат свого виклику
    assert isinstance(llm.calls[-1][-1], ToolMessage)
    assert result["messages"][-1].content == "Скасування не підтверджено."
    assert waiting_calls(app, THREAD) == []
    steps = logger.runs[0]["trajectory"]
    assert [step["node"] for step in steps] == [
        "agent",
        "human_review",
        "agent",
    ]
    assert "штраф 4900 грн" in steps[1]["input"]
    assert steps[1]["output"] == "відхилено: гість передумав"


def test_reject_answers_every_waiting_call():
    calls = [
        tool_call("cancel_booking", booking_id=ID_FREE),
        tool_call("cancel_booking", booking_id=ID_PENALTY),
    ]
    _, app, _ = start([ai("", *calls), ai("Нічого не скасовано.")])
    result = reject(app, THREAD, "забагато скасувань")

    answered = [
        message.tool_call_id
        for message in result["messages"]
        if isinstance(message, ToolMessage)
    ]
    assert answered == [call["id"] for call in calls]
    assert status_of(ID_FREE) == Status.CONFIRMED
    assert status_of(ID_PENALTY) == Status.CONFIRMED


def test_read_tool_from_the_same_step_runs_before_the_pause():
    calls = [
        tool_call("check_availability", **stay()),
        tool_call("book_room", **stay()),
    ]
    _, app, result = start([ai("", *calls), ai("Номер заброньовано.")])

    [availability] = tool_results(result)
    assert availability["data"]["available_rooms"] == 6
    assert [c["name"] for c in waiting_calls(app, THREAD)] == ["book_room"]
    assert len(hotel.BOOKINGS) == 5

    result = approve(app, THREAD)
    assert len(hotel.BOOKINGS) == 6
    assert tool_results(result)[-1]["data"]["paid_uah"] == 5200
    assert result["messages"][-1].content == "Номер заброньовано."


def test_pause_survives_restart(tmp_path):
    path = tmp_path / "agent_state.db"
    first, second = get_checkpointer(path), get_checkpointer(path)
    try:
        app = build_react_agent(ScriptedLLM([cancel()]), first)
        ask(app, "Скасуй бронювання", THREAD)

        # новий запуск програми: інше підключення до того самого файлу
        app = build_react_agent(ScriptedLLM([ai("Скасовано.")]), second)
        [call] = waiting_calls(app, THREAD)
        assert call["args"] == {"booking_id": ID_PENALTY}
        result = approve(app, THREAD)
    finally:
        first.conn.close()
        second.conn.close()

    assert status_of(ID_PENALTY) == Status.CANCELLED
    assert result["messages"][-1].content == "Скасовано."


def test_new_question_is_refused_while_action_waits():
    _, app, _ = start([cancel()])
    with pytest.raises(RuntimeError, match="approve"):
        ask(app, "А що зі сніданком?", THREAD)


def test_decision_without_waiting_action_is_an_error():
    _, app, _ = start([ai("Вітаю!")])
    with pytest.raises(RuntimeError, match="немає дій"):
        approve(app, THREAD)


def test_describe_cancellation_shows_penalty_and_refund():
    text = describe_call(tool_call("cancel_booking", booking_id=ID_PENALTY))
    assert ID_PENALTY in text
    assert "штраф 4900 грн" in text
    assert "повернення 9800 грн" in text


def test_describe_booking_shows_price():
    text = describe_call(tool_call("book_room", **stay(breakfast=True)))
    # (2600 + 350 * 2) * 2 = 6600
    assert "буде списано 6600 грн" in text
    assert "зі сніданком" in text


def test_describe_call_with_bad_arguments_shows_raw_call():
    text = describe_call(tool_call("cancel_booking", booking_id="123"))
    assert text.startswith("cancel_booking(")
