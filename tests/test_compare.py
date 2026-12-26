"""Тести показників порівняння ReAct і Plan-and-Execute.

Запуск: pytest tests/test_compare.py -v
"""

from agents.react_agent import build_react_agent
from demo.demo_compare import FACTS, measure, missing_facts
from fake_llm import ScriptedLLM, ai, tool_call

FULL_ANSWER = (
    "HB-100001: повернуть 3 600 грн. HB-100002: повернуть 9 800 грн, "
    "штраф 4 900 грн. HB-100003: кошти не повертаються. "
    "У номер люкс із собакою не можна."
)


def test_full_answer_has_all_facts():
    assert missing_facts(FULL_ANSWER) == []


def test_zero_penalty_is_not_zero_refund():
    answer = "HB-100003: сплачено 2600 грн. HB-100001: штраф 0 грн."
    assert "за HB-100003 не повернуть нічого" in missing_facts(answer)
    assert missing_facts(answer + " HB-100003: повернення 0 грн.") == [
        "є бронювання HB-100002",
        "за HB-100001 повернуть 3600 грн",
        "за HB-100002 повернуть 9800 грн",
        "у люкс із собакою не можна",
    ]


def test_pets_fact_needs_refusal_about_lux():
    fact = "у люкс із собакою не можна"
    allowed = "З собакою можна в люкс. У ресторан із тваринами не можна."
    assert fact in missing_facts(allowed)
    only = "З тваринами можна лише в номерах стандарт і комфорт."
    assert fact not in missing_facts(only)


def test_measure_counts_calls_from_trajectory():
    calls = [tool_call("list_bookings"), tool_call("list_bookings")]
    script = [ai("", *calls), ai("У вас є HB-100001 і HB-100002.")]
    run = measure(build_react_agent(ScriptedLLM(script)), "guest-1")

    assert run["llm_calls"] == 2
    assert run["tool_calls"] == 2
    assert run["steps"] == 3  # agent, tools, agent
    assert run["tokens"] == 0  # скриптована модель токенів не рахує
    assert run["facts"] == 2
    assert len(run["missing"]) == len(FACTS) - 2
