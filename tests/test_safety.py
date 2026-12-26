"""Тести запобіжників і логера траєкторії.

Запуск: pytest tests/test_safety.py -v
"""

import json

from agents.logger import MAX_FIELD_LENGTH, TrajectoryLogger
from agents.safety import MAX_STEPS, TIMEOUT_SECONDS, check_limits, find_loop

CALL = {"name": "calculate_refund", "args": {"booking_id": "HB-900001"}}
OTHER_ARGS = {"name": "calculate_refund", "args": {"booking_id": "HB-900002"}}
OTHER_TOOL = {"name": "list_bookings", "args": {}}


def test_default_limits_match_the_task():
    assert MAX_STEPS == 10
    assert TIMEOUT_SECONDS == 120


def test_limits_not_exceeded():
    assert (
        check_limits(step_count=2, elapsed=5, max_steps=10, timeout=120) == ""
    )


def test_max_steps_reached():
    reason = check_limits(step_count=10, elapsed=5, max_steps=10, timeout=120)
    assert "ліміт кроків (10)" in reason


def test_timeout_exceeded():
    reason = check_limits(step_count=2, elapsed=121, max_steps=10, timeout=120)
    assert "тайм-аут (120 с)" in reason


def test_loop_detected_on_third_identical_step():
    assert find_loop([[CALL]]) == ""
    assert find_loop([[CALL], [CALL]]) == ""
    assert find_loop([[CALL], [CALL], [CALL]]) == "calculate_refund"


def test_different_tools_are_not_a_loop():
    assert find_loop([[CALL], [OTHER_TOOL], [CALL]]) == ""


def test_same_tool_with_other_args_is_not_a_loop():
    assert find_loop([[CALL], [OTHER_ARGS], [CALL]]) == ""


def test_duplicates_in_one_step_are_not_a_loop():
    assert find_loop([[CALL, CALL, CALL, CALL]]) == ""


def test_loop_detected_among_other_calls():
    steps = [[CALL, OTHER_TOOL], [OTHER_ARGS, CALL], [CALL]]
    assert find_loop(steps) == "calculate_refund"


def test_only_last_steps_are_checked():
    # коло було раніше, але останній крок уже інший
    assert find_loop([[CALL], [CALL], [CALL], [OTHER_TOOL]]) == ""


def test_max_repeats_can_be_changed():
    assert find_loop([[CALL], [CALL]], max_repeats=2) == "calculate_refund"


def test_logger_saves_all_steps(tmp_path):
    logger = TrajectoryLogger()
    logger.start_run("тестовий запит", "t-1", agent="react")
    logger.log_step("t-1", "agent", "тестовий запит", "", [CALL])
    logger.log_step("t-1", "tools", "calculate_refund", "я" * 5000, [CALL])

    path = tmp_path / "trajectory.json"
    logger.save(str(path))
    run = json.loads(path.read_text(encoding="utf-8"))[0]

    assert run["agent"] == "react"
    assert run["query"] == "тестовий запит"
    assert run["thread_id"] == "t-1"
    assert run["total_steps"] == 2
    assert [s["node"] for s in run["trajectory"]] == ["agent", "tools"]
    assert run["trajectory"][0]["tool_calls"] == [CALL]
    assert len(run["trajectory"][1]["output"]) == MAX_FIELD_LENGTH
    for field in ("step", "timestamp", "duration_ms", "elapsed_ms"):
        assert field in run["trajectory"][0]


def test_logger_keeps_sessions_separately():
    logger = TrajectoryLogger()
    logger.start_run("перший запит", "t-1")
    logger.start_run("другий запит", "t-2")
    # кроки двох сесій надходять упереміш
    logger.log_step("t-2", "agent", "другий запит", "")
    logger.log_step("t-1", "agent", "перший запит", "відповідь")
    logger.log_step("t-2", "tools", "list_bookings", "результат")

    assert [run["query"] for run in logger.runs] == [
        "перший запит",
        "другий запит",
    ]
    assert [run["total_steps"] for run in logger.runs] == [1, 2]


def test_logger_starts_new_run_for_each_request():
    logger = TrajectoryLogger()
    logger.start_run("перший запит", "t-1")
    logger.log_step("t-1", "agent", "перший запит", "відповідь")
    logger.start_run("другий запит", "t-1")
    logger.log_step("t-1", "agent", "другий запит", "відповідь")

    assert [run["total_steps"] for run in logger.runs] == [1, 1]


def test_logger_appends_to_existing_file(tmp_path):
    path = tmp_path / "trajectory.json"
    logger = TrajectoryLogger()
    for query in ("перший запит", "другий запит"):
        logger.start_run(query, "t-1")
        logger.log_step("t-1", "agent", query, "відповідь")
        logger.save(str(path))
    assert len(json.loads(path.read_text(encoding="utf-8"))) == 2

    logger.start_run("третій запит", "t-1")
    logger.save(str(path), append=False)
    assert len(json.loads(path.read_text(encoding="utf-8"))) == 1
