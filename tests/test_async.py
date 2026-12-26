"""Тести async-версії агента: AsyncSqliteSaver і ainvoke.

Модель скриптована, файл стану лежить у тимчасовій папці.
Запуск: pytest tests/test_async.py -v
"""

import asyncio

import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from agents.async_session import ask_async
from agents.plan_execute import build_plan_execute_agent
from agents.plan_schemas import Plan
from agents.react_agent import build_react_agent, make_config
from agents.session import approve
from config import get_checkpointer
from conftest import ID_FREE
from domain import hotel
from domain.hotel import Status
from fake_llm import ScriptedLLM, ai, tool_call

QUESTION = "Які в мене бронювання?"


def bookings_script(answer: str = "У вас п'ять бронювань.") -> list:
    """Скрипт моделі: один виклик інструмента і відповідь."""
    return [ai("", tool_call("list_bookings")), ai(answer)]


def run_async(path, scenario):
    """Виконує сценарій з AsyncSqliteSaver у файлі path."""

    async def main():
        async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
            return await scenario(saver)

    return asyncio.run(main())


def test_ask_async_runs_react_loop(tmp_path):
    async def scenario(saver):
        app = build_react_agent(ScriptedLLM(bookings_script()), saver)
        return await ask_async(app, QUESTION, "guest-1")

    result = run_async(tmp_path / "agent_state.db", scenario)
    types = [message.type for message in result["messages"]]
    assert types == ["human", "ai", "tool", "ai"]
    assert result["next"] == ()
    assert result["waiting"] == []


def test_sessions_run_together_and_stay_separate(tmp_path):
    async def scenario(saver):
        asks = []
        for number in (1, 2, 3):
            llm = ScriptedLLM(bookings_script(f"Відповідь гостю {number}."))
            app = build_react_agent(llm, saver)
            asks.append(ask_async(app, QUESTION, f"guest-{number}"))
        return await asyncio.gather(*asks)

    results = run_async(tmp_path / "agent_state.db", scenario)
    answers = [result["messages"][-1].content for result in results]
    assert answers == [f"Відповідь гостю {number}." for number in (1, 2, 3)]
    assert all(len(result["messages"]) == 4 for result in results)


def test_sync_version_reads_state_saved_by_async(tmp_path):
    path = tmp_path / "agent_state.db"

    async def scenario(saver):
        app = build_react_agent(ScriptedLLM(bookings_script()), saver)
        await ask_async(app, QUESTION, "guest-1")

    run_async(path, scenario)
    saver = get_checkpointer(path)
    try:
        app = build_react_agent(ScriptedLLM([]), saver)
        snapshot = app.get_state(make_config("guest-1"))
    finally:
        saver.conn.close()
    assert len(snapshot.values["messages"]) == 4
    assert snapshot.next == ()


def test_risky_action_waits_and_sync_approve_finishes(tmp_path):
    path = tmp_path / "agent_state.db"
    call = tool_call("cancel_booking", booking_id=ID_FREE)

    async def scenario(saver):
        app = build_react_agent(ScriptedLLM([ai("", call)]), saver)
        result = await ask_async(app, "Скасуй бронювання", "guest-1")
        with pytest.raises(RuntimeError, match="незавершений запит"):
            await ask_async(app, "Нове запитання", "guest-1")
        return result

    result = run_async(path, scenario)
    assert [c["name"] for c in result["waiting"]] == ["cancel_booking"]
    assert hotel.find_booking(ID_FREE)["status"] == Status.CONFIRMED

    # рішення приймає синхронна версія: стан у тому самому файлі
    saver = get_checkpointer(path)
    try:
        app = build_react_agent(ScriptedLLM([ai("Скасовано.")]), saver)
        result = approve(app, "guest-1")
    finally:
        saver.conn.close()
    assert hotel.find_booking(ID_FREE)["status"] == Status.CANCELLED
    assert result["messages"][-1].content == "Скасовано."


def test_plan_execute_runs_async(tmp_path):
    step = "Отримати бронювання гостя"
    script = [
        Plan(goal="Допомогти гостю", steps=[step]),
        *bookings_script("П'ять бронювань."),
        ai("У вас п'ять бронювань."),
    ]

    async def scenario(saver):
        app = build_plan_execute_agent(ScriptedLLM(script), saver)
        return await ask_async(app, QUESTION, "guest-1")

    result = run_async(tmp_path / "agent_state.db", scenario)
    assert result["past_steps"] == [[step, "П'ять бронювань."]]
    assert result["messages"][-1].content == "У вас п'ять бронювань."
