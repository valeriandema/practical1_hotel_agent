"""Тести Plan-and-Execute на скриптованій моделі, без звернень до OpenAI.

Кроки плану виконує справжній ReAct-граф зі справжніми інструментами,
дані для них підставляє conftest.py.
Запуск: pytest tests/test_plan_execute.py -v
"""

from datetime import date

import pytest
from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError

from agents import plan_execute, react_agent
from agents.hitl import waiting_calls
from agents.logger import logger
from agents.plan_execute import build_plan_execute_agent
from agents.plan_schemas import MAX_PLAN_STEPS, Plan, ReplanDecision
from agents.session import approve, ask, reject, resume
from config import get_checkpointer
from conftest import ID_FREE, ID_PENALTY
from domain import hotel
from domain.hotel import Status
from fake_llm import ScriptedLLM, ai, tool_call

THREAD = "guest-1"
LIST = "Отримати підтверджені бронювання гостя"
REFUND = f"Порахувати суму повернення за бронювання {ID_FREE}"
CANCEL = f"Скасувати бронювання {ID_PENALTY}"


def plan(*steps: str) -> Plan:
    """План із заданих кроків."""
    return Plan(goal="Допомогти гостю", steps=list(steps))


def decision(action: str, *steps: str) -> ReplanDecision:
    """Рішення replanner; для replan - з новими кроками."""
    return ReplanDecision(
        reasoning="пояснення", action=action, updated_steps=list(steps)
    )


def list_step() -> list:
    """Відповіді моделі на крок LIST: виклик інструмента і підсумок."""
    call = tool_call("list_bookings", status="підтверджено")
    return [ai("", call), ai("Три підтверджені бронювання.")]


def refund_step() -> list:
    """Відповіді моделі на крок REFUND: виклик інструмента і підсумок."""
    call = tool_call("calculate_refund", booking_id=ID_FREE)
    return [ai("", call), ai("Повернуть 3600 грн.")]


def cancel_call():
    """Відповідь моделі на крок CANCEL: виклик ризикового інструмента."""
    return ai("", tool_call("cancel_booking", booking_id=ID_PENALTY))


def start(responses: list, **limits):
    """Запускає агента зі скриптованою моделлю до відповіді або паузи."""
    llm = ScriptedLLM(responses)
    app = build_plan_execute_agent(llm)
    return llm, app, ask(app, "Запит гостя", THREAD, **limits)


def done_steps(result: dict) -> list[str]:
    """Назви виконаних кроків плану."""
    return [step for step, _ in result["past_steps"]]


class FakeClock:
    """Годинник для тесту тайм-ауту: кожне звернення додає 30 секунд."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self) -> float:
        self.now += 30
        return self.now


def test_plan_steps_are_cleaned():
    assert plan(" перший ", "", "  ", "другий").steps == ["перший", "другий"]
    long_plan = plan(*[f"крок {number}" for number in range(9)])
    assert len(long_plan.steps) == MAX_PLAN_STEPS


def test_replan_without_steps_becomes_continue():
    assert decision("replan").action == "continue"
    assert decision("replan", "новий крок").action == "replan"
    assert decision("replan", "новий крок").updated_steps == ["новий крок"]


def test_unknown_action_is_rejected():
    with pytest.raises(ValidationError):
        decision("stop")


def test_graph_is_plan_execute_replan():
    graph = build_plan_execute_agent(ScriptedLLM([])).get_graph()
    edges = {(edge.source, edge.target) for edge in graph.edges}
    assert ("planner", "executor") in edges
    assert ("executor", "replanner") in edges
    assert ("replanner", "executor") in edges
    assert ("replanner", "finalize") in edges
    assert ("finalize", "__end__") in edges


def test_plan_is_executed_step_by_step():
    script = [
        plan(LIST, REFUND),
        *list_step(),
        decision("continue"),
        *refund_step(),
        ai("У вас три бронювання, за перше повернуть 3600 грн."),
    ]
    llm, _, result = start(script)

    assert result["past_steps"] == [
        [LIST, "Три підтверджені бронювання."],
        [REFUND, "Повернуть 3600 грн."],
    ]
    assert result["plan"] == []
    assert result["step_count"] == 2
    assert result["stop_reason"] == ""
    assert [message.type for message in result["messages"]] == ["human", "ai"]
    assert result["messages"][-1].content.startswith("У вас три бронювання")
    assert llm.responses == []
    # planner знає сьогоднішню дату і можливості виконавця
    planner_system = llm.calls[0][0]
    assert isinstance(planner_system, SystemMessage)
    assert date.today().isoformat() in planner_system.content
    assert "calculate_refund" in planner_system.content
    # другий крок виконує ReAct-агент, який бачить результат першого
    system, task = llm.calls[4]
    assert "Ти асистент гостя готелю" in system.content
    assert "Три підтверджені бронювання." in task.content
    assert REFUND in task.content


def test_step_is_executed_with_real_tools():
    llm, _, _ = start([plan(REFUND), *refund_step(), ai("Готово.")])
    # після виклику інструмента ReAct-агент отримав його результат
    tool_message = llm.calls[2][-1]
    assert isinstance(tool_message, ToolMessage)
    assert '"refund_uah": 3600' in tool_message.content


def test_replanner_can_change_remaining_steps():
    script = [
        plan(LIST, "Зайвий крок"),
        *list_step(),
        decision("replan", REFUND),
        *refund_step(),
        ai("Готово."),
    ]
    _, _, result = start(script)
    assert done_steps(result) == [LIST, REFUND]


def test_replanner_can_finish_early():
    script = [
        plan(LIST, "Зайвий крок"),
        *list_step(),
        decision("finish"),
        ai("Готово."),
    ]
    llm, _, result = start(script)
    assert done_steps(result) == [LIST]
    assert result["plan"] == []
    assert result["messages"][-1].content == "Готово."
    assert llm.responses == []


def test_empty_plan_goes_straight_to_answer():
    _, _, result = start([plan(), ai("Вітаю!")])
    assert result["past_steps"] == []
    assert result["messages"][-1].content == "Вітаю!"


def test_plan_step_limit_stops_the_work():
    script = [plan(LIST, REFUND), *list_step(), ai("Роботу зупинено.")]
    llm, _, result = start(script, max_steps=1)

    assert "ліміт кроків (1)" in result["stop_reason"]
    assert done_steps(result) == [LIST]
    # для часткової відповіді модель отримала причину зупинки
    assert "ліміт кроків (1)" in llm.calls[-1][-1].content
    assert result["messages"][-1].content == "Роботу зупинено."


def test_finished_plan_at_the_limit_is_not_a_stop():
    _, _, result = start(
        [plan(LIST), *list_step(), ai("Готово.")], max_steps=1
    )
    assert result["stop_reason"] == ""
    assert result["messages"][-1].content == "Готово."


def test_timeout_stops_the_work(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(plan_execute, "time", clock)
    monkeypatch.setattr(react_agent, "time", clock)
    script = [plan(LIST, REFUND), ai("Роботу зупинено через тайм-аут.")]
    _, _, result = start(script, timeout=10)

    assert "тайм-аут (10 с)" in result["stop_reason"]
    assert result["past_steps"] == []


def test_session_remembers_previous_request():
    script = [
        plan(LIST),
        *list_step(),
        ai("У вас три бронювання."),
        plan(REFUND),
        *refund_step(),
        ai("Повернуть 3600 грн."),
    ]
    llm, app, _ = start(script)
    result = ask(app, "А скільки повернуть за перше?", THREAD)

    # planner другого запиту бачить попередній запит і відповідь
    second_planner_call = llm.calls[4]
    types = [message.type for message in second_planner_call]
    assert types == ["system", "human", "ai", "human"]
    # виконані кроки рахуються лише для останнього запиту
    assert done_steps(result) == [REFUND]
    assert result["step_count"] == 1
    assert len(result["messages"]) == 4


def test_crash_after_step_and_resume(tmp_path):
    path = tmp_path / "agent_state.db"
    first, second = get_checkpointer(path), get_checkpointer(path)
    try:
        llm = ScriptedLLM([plan(LIST, REFUND), *list_step()])
        app = build_plan_execute_agent(llm, first)
        result = ask(app, "Запит гостя", THREAD, stop_after="executor")
        assert result["next"] == ("replanner",)
        assert done_steps(result) == [LIST]

        # новий запуск програми: інше підключення до того самого файлу
        llm = ScriptedLLM(
            [decision("continue"), *refund_step(), ai("Готово.")]
        )
        app = build_plan_execute_agent(llm, second)
        with pytest.raises(RuntimeError, match="resume"):
            ask(app, "Нове запитання", THREAD)
        result = resume(app, THREAD)
    finally:
        first.conn.close()
        second.conn.close()

    # planner і перший крок не повторювались
    assert done_steps(result) == [LIST, REFUND]
    assert result["next"] == ()
    assert result["messages"][-1].content == "Готово."
    assert llm.responses == []


def test_failure_inside_step_resumes_from_checkpoint():
    saver = InMemorySaver()
    # скрипт закінчується посеред кроку: наступний виклик моделі падає
    call = tool_call("calculate_refund", booking_id=ID_FREE)
    llm = ScriptedLLM([plan(REFUND), ai("", call)])
    with pytest.raises(AssertionError, match="немає відповідей"):
        ask(build_plan_execute_agent(llm, saver), "Запит гостя", THREAD)

    llm = ScriptedLLM([ai("Повернуть 3600 грн."), ai("Готово.")])
    result = resume(build_plan_execute_agent(llm, saver), THREAD)
    # ReAct-агент продовжив після виклику інструмента, а не почав крок заново
    types = [message.type for message in llm.calls[0]]
    assert types == ["system", "human", "ai", "tool"]
    assert result["past_steps"] == [[REFUND, "Повернуть 3600 грн."]]
    assert result["messages"][-1].content == "Готово."


def test_risky_step_waits_for_human():
    script = [plan(CANCEL), cancel_call(), ai("Скасовано."), ai("Готово.")]
    llm, app, result = start(script)

    # на паузі стоїть ReAct-агент усередині вузла executor
    assert result["next"] == ("executor",)
    assert [call["name"] for call in result["waiting"]] == ["cancel_booking"]
    assert waiting_calls(app, THREAD) == result["waiting"]
    assert hotel.find_booking(ID_PENALTY)["status"] == Status.CONFIRMED
    with pytest.raises(RuntimeError, match="approve"):
        resume(app, THREAD)

    result = approve(app, THREAD)
    assert hotel.find_booking(ID_PENALTY)["status"] == Status.CANCELLED
    assert result["past_steps"] == [[CANCEL, "Скасовано."]]
    assert result["messages"][-1].content == "Готово."
    assert result["waiting"] == []
    # ReAct-агент продовжив зі свого стану, а не почав крок заново
    types = [message.type for message in llm.calls[2]]
    assert types == ["system", "human", "ai", "tool"]


def test_rejected_step_goes_to_replanner():
    script = [
        plan(CANCEL, LIST),
        cancel_call(),
        ai("Скасування відхилено: гість передумав."),
        decision("finish"),
        ai("Бронювання не скасовано."),
    ]
    llm, app, _ = start(script)
    result = reject(app, THREAD, "гість передумав")

    assert hotel.find_booking(ID_PENALTY)["status"] == Status.CONFIRMED
    # ReAct-агент отримав відмову як результат свого виклику
    refusal = llm.calls[2][-1]
    assert isinstance(refusal, ToolMessage)
    assert "гість передумав" in refusal.content
    # replanner бачить результат відхиленого кроку
    assert "Скасування відхилено" in llm.calls[3][0].content
    assert done_steps(result) == [CANCEL]
    assert result["messages"][-1].content == "Бронювання не скасовано."


def test_pause_inside_plan_survives_restart(tmp_path):
    path = tmp_path / "agent_state.db"
    first, second = get_checkpointer(path), get_checkpointer(path)
    try:
        app = build_plan_execute_agent(
            ScriptedLLM([plan(CANCEL), cancel_call()]), first
        )
        ask(app, "Скасуй бронювання", THREAD)

        # новий запуск програми: інше підключення до того самого файлу
        llm = ScriptedLLM([ai("Скасовано."), ai("Готово.")])
        app = build_plan_execute_agent(llm, second)
        [call] = waiting_calls(app, THREAD)
        assert call["args"] == {"booking_id": ID_PENALTY}
        result = approve(app, THREAD)
    finally:
        first.conn.close()
        second.conn.close()

    assert hotel.find_booking(ID_PENALTY)["status"] == Status.CANCELLED
    assert result["messages"][-1].content == "Готово."


def test_trajectory_has_plan_and_react_steps():
    logger.clear()
    start([plan(LIST), *list_step(), ai("Готово.")])
    [run] = logger.runs
    assert run["agent"] == "plan_execute"
    nodes = [step["node"] for step in run["trajectory"]]
    assert nodes == [
        "planner",
        "agent",
        "tools",
        "agent",
        "executor",
        "finalize",
    ]
