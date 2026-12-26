"""Тести ReAct-циклу на скриптованій моделі, без звернень до OpenAI.

Інструменти справжні, дані для них підставляє conftest.py.
Запуск: pytest tests/test_react_loop.py -v
"""

from datetime import date
from types import SimpleNamespace

from langchain_core.messages import SystemMessage, ToolMessage

from agents import agent_tools, react_agent
from agents.logger import logger
from agents.react_agent import build_react_agent
from agents.session import ask
from conftest import ID_FREE, ID_PENALTY
from fake_llm import ScriptedLLM, ai, tool_call, tool_results


def run(responses: list, question: str = "Питання гостя", **limits):
    """Запускає агента зі скриптованою моделлю на одному запиті."""
    llm = ScriptedLLM(responses)
    result = ask(build_react_agent(llm), question, "test", **limits)
    return llm, result


def refund_call(booking_id: str = ID_FREE):
    """Відповідь моделі з викликом calculate_refund."""
    return ai("", tool_call("calculate_refund", booking_id=booking_id))


class FakeClock:
    """Годинник для тесту тайм-ауту: кожне звернення додає 30 секунд."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self) -> float:
        self.now += 30
        return self.now


def test_graph_is_a_react_loop():
    graph = build_react_agent(ScriptedLLM([])).get_graph()
    edges = {(edge.source, edge.target) for edge in graph.edges}
    assert ("agent", "tools") in edges
    assert ("tools", "agent") in edges
    assert ("agent", "__end__") in edges


def test_model_gets_system_prompt_and_tools():
    llm, _ = run([ai("Вітаю!")], question="Добрий день")
    system, question = llm.calls[0]
    assert isinstance(system, SystemMessage)
    assert date.today().isoformat() in system.content
    assert question.content == "Добрий день"
    assert llm.tool_names == [
        "list_bookings",
        "check_availability",
        "calculate_refund",
        "book_room",
        "cancel_booking",
        "search_knowledge",
    ]


def test_agent_answers_without_tools():
    _, result = run([ai("Вітаю! Чим можу допомогти?")])
    assert result["messages"][-1].content == "Вітаю! Чим можу допомогти?"
    assert result["step_count"] == 1
    assert tool_results(result) == []


def test_agent_calls_tool_and_uses_its_result():
    llm, result = run(
        [
            ai("", tool_call("list_bookings", status="підтверджено")),
            ai("У вас три підтверджені бронювання."),
        ]
    )
    types = [message.type for message in result["messages"]]
    assert types == ["human", "ai", "tool", "ai"]
    [bookings] = tool_results(result)
    assert bookings["status"] == "success"
    assert len(bookings["data"]) == 3
    # на другому кроці модель отримала результат інструмента
    assert isinstance(llm.calls[1][-1], ToolMessage)
    answer = result["messages"][-1].content
    assert answer == "У вас три підтверджені бронювання."
    assert result["step_count"] == 2
    assert result["stop_reason"] == ""


def test_several_tool_calls_in_one_step():
    calls = [
        tool_call("calculate_refund", booking_id=ID_FREE),
        tool_call("calculate_refund", booking_id=ID_PENALTY),
    ]
    _, result = run([ai("", *calls), ai("Готово.")])
    refunds = [r["data"]["refund_uah"] for r in tool_results(result)]
    assert refunds == [3600, 9800]
    answered = [
        message.tool_call_id
        for message in result["messages"]
        if isinstance(message, ToolMessage)
    ]
    assert answered == [call["id"] for call in calls]


def test_tool_error_goes_back_to_model():
    _, result = run(
        [
            refund_call("123"),
            refund_call(ID_FREE),
            ai("Вам повернуть 3600 грн."),
        ]
    )
    first, second = tool_results(result)
    assert first["status"] == "error"
    assert first["error"].startswith("Помилка валідації")
    assert second["status"] == "success"
    assert result["step_count"] == 3


def test_unknown_tool_returns_json_error():
    _, result = run([ai("", tool_call("delete_bookings")), ai("Не можу.")])
    [answer] = tool_results(result)
    assert answer["status"] == "error"
    assert "'delete_bookings' не існує" in answer["error"]


def test_tool_exception_returns_json_error(monkeypatch):
    def broken_tool(args):
        raise RuntimeError("немає зв'язку з базою")

    broken = SimpleNamespace(invoke=broken_tool)
    monkeypatch.setitem(agent_tools.TOOLS_BY_NAME, "list_bookings", broken)
    _, result = run([ai("", tool_call("list_bookings")), ai("Не вдалося.")])
    [answer] = tool_results(result)
    assert answer["status"] == "error"
    assert "немає зв'язку з базою" in answer["error"]


def test_max_steps_stops_the_loop():
    llm, result = run(
        [
            ai("", tool_call("list_bookings")),
            refund_call(ID_FREE),
            ai("Роботу зупинено, встиг з'ясувати лише частину."),
        ],
        max_steps=2,
    )
    assert "ліміт кроків (2)" in result["stop_reason"]
    assert result["step_count"] == 2
    assert len(tool_results(result)) == 2
    # для часткової відповіді модель отримала причину зупинки
    assert "ліміт кроків (2)" in llm.calls[-1][-1].content
    assert result["messages"][-1].content.startswith("Роботу зупинено")


def test_timeout_stops_the_loop(monkeypatch):
    # кожен вузол "триває" 30 с: після двох кроків і двох викликів
    # інструментів витрачено 120 с, а дозволено 100
    monkeypatch.setattr(react_agent, "time", FakeClock())
    _, result = run(
        [
            ai("", tool_call("list_bookings")),
            refund_call(ID_FREE),
            ai("Роботу зупинено через тайм-аут."),
        ],
        timeout=100,
    )
    assert "тайм-аут (100 с)" in result["stop_reason"]
    assert result["time_spent"] == 120
    assert result["step_count"] == 2
    assert result["messages"][-1].content.startswith("Роботу зупинено")


def test_repeated_call_stops_the_loop():
    _, result = run(
        [
            refund_call(),
            refund_call(),
            refund_call(),
            ai("Роботу зупинено: я повторював той самий виклик."),
        ]
    )
    assert "зациклення на виклику calculate_refund" in result["stop_reason"]
    assert result["step_count"] == 3
    # третій однаковий виклик не виконано і в історію не записано
    assert len(tool_results(result)) == 2
    assert not result["messages"][-1].tool_calls


def test_each_node_logs_its_step():
    logger.clear()
    run(
        [ai("", tool_call("list_bookings")), ai("Готово.")],
        question="Які в мене бронювання?",
    )
    [trajectory] = logger.runs
    assert trajectory["agent"] == "react"
    assert trajectory["query"] == "Які в мене бронювання?"
    assert trajectory["thread_id"] == "test"
    steps = trajectory["trajectory"]
    assert [step["node"] for step in steps] == ["agent", "tools", "agent"]
    assert steps[0]["tool_calls"][0]["name"] == "list_bookings"
    assert '"status": "success"' in steps[1]["output"]
    assert steps[2]["output"] == "Готово."
