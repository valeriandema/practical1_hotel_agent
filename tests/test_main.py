"""Тести командного рядка: кожна команда відкриває файл стану заново.

Запуск: pytest tests/test_main.py -v
"""

import json
from functools import partial

import pytest

import main
from agents.logger import logger
from agents.react_agent import build_react_agent
from config import get_checkpointer
from conftest import ID_FREE
from domain import hotel
from domain.hotel import Status
from fake_llm import ScriptedLLM, ai, tool_call


@pytest.fixture
def cli(tmp_path, monkeypatch):
    """Виконує команду зі скриптованою моделлю і файлами в tmp_path."""
    path = tmp_path / "agent_state.db"
    monkeypatch.setattr(
        main, "get_checkpointer", lambda: get_checkpointer(path)
    )
    monkeypatch.setattr(main, "TRAJECTORY_DIR", tmp_path)
    logger.clear()

    def run(responses: list, *argv: str) -> None:
        builder = partial(build_react_agent, ScriptedLLM(responses))
        monkeypatch.setitem(main.BUILDERS, "react", builder)
        main.main(list(argv))

    return run


def test_state_command_reads_session_of_previous_run(cli, capsys):
    script = [ai("", tool_call("list_bookings")), ai("У вас п'ять бронювань.")]
    cli(script, "ask", "Які в мене бронювання?")
    assert "[FINAL_ANSWER] У вас п'ять бронювань." in capsys.readouterr().out

    cli([], "state")
    printed = capsys.readouterr().out
    assert "thread_id: react-cli" in printed
    assert "повідомлень в історії: 4" in printed


def test_approve_command_finishes_risky_action(cli, capsys, tmp_path):
    call = tool_call("cancel_booking", booking_id=ID_FREE)
    cli([ai("", call)], "ask", "Скасуй бронювання", "--thread", "guest-1")
    assert "[WAITING_APPROVAL] Скасувати бронювання" in capsys.readouterr().out
    assert hotel.find_booking(ID_FREE)["status"] == Status.CONFIRMED

    cli([], "state", "--thread", "guest-1")
    assert "[WAITING_APPROVAL]" in capsys.readouterr().out

    cli([ai("Скасовано.")], "approve", "--thread", "guest-1")
    assert hotel.find_booking(ID_FREE)["status"] == Status.CANCELLED
    assert "[FINAL_ANSWER] Скасовано." in capsys.readouterr().out
    # кожна команда дописала свій запуск у траєкторію
    runs = json.loads((tmp_path / "trajectory_cli.json").read_text("utf-8"))
    assert [run["query"] for run in runs] == ["Скасуй бронювання", "approve"]


def test_reject_command_keeps_booking(cli, capsys):
    call = tool_call("cancel_booking", booking_id=ID_FREE)
    cli([ai("", call)], "ask", "Скасуй бронювання")
    cli([ai("Залишаю бронювання.")], "reject", "гість передумав")
    assert hotel.find_booking(ID_FREE)["status"] == Status.CONFIRMED
    assert "[FINAL_ANSWER] Залишаю бронювання." in capsys.readouterr().out


def test_command_without_waiting_action_exits_with_error(cli):
    with pytest.raises(SystemExit, match="немає дій, що чекають рішення"):
        cli([], "approve")
    with pytest.raises(SystemExit, match="немає обірваного запиту"):
        cli([], "resume")


def test_ask_needs_question(cli):
    with pytest.raises(SystemExit):
        cli([], "ask")
