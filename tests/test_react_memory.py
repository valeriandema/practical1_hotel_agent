"""Тести пам'яті сесії: стан агента зберігає SqliteSaver у файл.

Запуск: pytest tests/test_react_memory.py -v
Файл стану створюється в тимчасовій папці, модель скриптована.
"""

import pytest

from agents.react_agent import build_react_agent, make_config
from agents.session import ask, resume
from config import get_checkpointer
from fake_llm import ScriptedLLM, ai, tool_call

QUESTION = "Які в мене бронювання?"


@pytest.fixture
def open_agent(tmp_path):
    """Новий «запуск програми»: спільний лише файл стану на диску."""
    savers = []

    def open_one(responses: list):
        saver = get_checkpointer(tmp_path / "agent_state.db")
        savers.append(saver)
        llm = ScriptedLLM(responses)
        return llm, build_react_agent(llm, saver)

    yield open_one
    for saver in savers:
        saver.conn.close()


def bookings_script() -> list:
    """Скрипт моделі: один виклик інструмента і відповідь."""
    return [ai("", tool_call("list_bookings")), ai("У вас п'ять бронювань.")]


def test_agent_remembers_previous_request_after_restart(open_agent):
    _, app = open_agent(bookings_script())
    ask(app, QUESTION, "guest-1")

    llm, app = open_agent([ai("Найближчий заїзд сьогодні.")])
    result = ask(app, "А коли найближчий заїзд?", "guest-1")

    # модель отримала попередній запит, результат інструмента і відповідь
    types = [message.type for message in llm.calls[0]]
    assert types == ["system", "human", "ai", "tool", "ai", "human"]
    assert llm.calls[0][1].content == QUESTION
    assert len(result["messages"]) == 6
    # лічильник кроків рахує лише останній запит
    assert result["step_count"] == 1


def test_other_session_does_not_see_the_history(open_agent):
    _, app = open_agent(bookings_script())
    ask(app, QUESTION, "guest-1")

    llm, app = open_agent([ai("Вітаю!")])
    result = ask(app, "Добрий день", "guest-2")

    assert [message.type for message in llm.calls[0]] == ["system", "human"]
    assert len(result["messages"]) == 2


def test_get_state_returns_saved_snapshot(open_agent):
    _, app = open_agent(bookings_script())
    ask(app, QUESTION, "guest-1")

    _, app = open_agent([])
    snapshot = app.get_state(make_config("guest-1"))

    assert len(snapshot.values["messages"]) == 4
    assert snapshot.values["step_count"] == 2
    assert snapshot.next == ()  # запит виконано, наступного вузла немає
    assert snapshot.config["configurable"]["checkpoint_id"]
    assert app.get_state(make_config("guest-2")).values == {}


def test_state_history_keeps_every_step(open_agent):
    _, app = open_agent(bookings_script())
    ask(app, QUESTION, "guest-1")

    history = list(app.get_state_history(make_config("guest-1")))
    # checkpoint до запиту, після запитання і після кожного з трьох вузлів
    sizes = [len(snapshot.values.get("messages", [])) for snapshot in history]
    assert sorted(sizes) == [0, 1, 2, 3, 4]


def test_request_resumes_after_crash(open_agent):
    _, app = open_agent([ai("", tool_call("list_bookings"))])
    result = ask(app, QUESTION, "guest-1", stop_after="agent")
    # модель попросила інструмент, але виконати його програма не встигла
    assert result["next"] == ("tools",)

    _, app = open_agent([ai("У вас п'ять бронювань.")])
    result = resume(app, "guest-1")
    types = [message.type for message in result["messages"]]
    assert types == ["human", "ai", "tool", "ai"]
    assert result["next"] == ()


def test_resume_needs_interrupted_request(open_agent):
    _, app = open_agent([ai("Вітаю!")])
    with pytest.raises(RuntimeError, match="немає обірваного запиту"):
        resume(app, "guest-1")  # сесії ще немає
    ask(app, "Добрий день", "guest-1")
    with pytest.raises(RuntimeError, match="немає обірваного запиту"):
        resume(app, "guest-1")  # запит уже завершено


def test_limits_apply_to_each_request_separately(open_agent):
    script = [
        ai("", tool_call("list_bookings")),
        ai("Роботу зупинено, встиг лише отримати список."),
        ai("У вас п'ять бронювань."),
    ]
    _, app = open_agent(script)
    stopped = ask(app, QUESTION, "guest-1", max_steps=1)
    assert "ліміт кроків (1)" in stopped["stop_reason"]

    result = ask(app, "Повтори, будь ласка", "guest-1")
    assert result["stop_reason"] == ""
    assert result["step_count"] == 1
    assert result["messages"][-1].content == "У вас п'ять бронювань."


def test_same_question_again_is_not_a_loop(open_agent):
    script = [message for _ in range(3) for message in bookings_script()]
    _, app = open_agent(script)
    for _ in range(3):
        # той самий виклик тричі, але в трьох різних запитах
        result = ask(app, QUESTION, "guest-1")
        assert result["stop_reason"] == ""
    assert len(result["messages"]) == 12
