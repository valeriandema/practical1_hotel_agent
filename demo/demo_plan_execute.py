"""Демо Plan-and-Execute на живій моделі: план, replanner, збій, людина.

Кроки плану виконує ReAct-агент. У другому і третьому сценаріях перший
крок показує, що люкс зайнятий, і решта плану втрачає сенс. У четвертому
виконання обривається після кроку і продовжується зі стану
в agent_state.db, у п'ятому ризикові дії чекають рішення людини.

Запуск: python -m demo.demo_plan_execute
"""

from agents.logger import logger
from agents.plan_execute import build_plan_execute_agent
from agents.session import (
    approve,
    ask,
    print_result,
    print_state,
    reject,
    resume,
)
from config import TRAJECTORY_DIR, get_checkpointer
from domain.hotel import days_from_today

BUSY_DATE = days_from_today(2)  # на ці дати обидва люкси зайняті
PLAN_QUESTION = (
    "Які в мене підтверджені бронювання, скільки повернуть за скасування "
    "кожного і чи можна в номер люкс із собакою?"
)
IF_QUESTION = (
    f"Хочу люкс на двох з {BUSY_DATE} на 3 ночі: перевір, чи він вільний, "
    "і забронюй. Якщо люкс зайнятий, запропонуй вільний номер іншого "
    "типу на ці ж дати, але його не бронюй."
)
BUSY_QUESTION = f"Забронюй люкс на двох з {BUSY_DATE} на 3 ночі."
CRASH_QUESTION = (
    f"Скільки коштує комфорт на двох з {days_from_today(20)} на 3 ночі "
    "зі сніданком і чи є в готелі паркінг?"
)
HITL_QUESTION = (
    "Скасуй бронювання HB-100003 і забронюй стандарт на двох "
    f"з {days_from_today(30)} на 2 ночі."
)


def open_agent():
    """Відкриває агента з новим підключенням до файлу стану."""
    return build_plan_execute_agent(checkpointer=get_checkpointer())


def start(app, title: str, question: str, thread_id: str, **options) -> dict:
    """Починає сценарій у новій сесії і друкує, чим він закінчився."""
    print(f"\n=== {title} ===")
    app.checkpointer.delete_thread(thread_id)
    print(f"[USER] {question}")
    result = ask(app, question, thread_id, **options)
    print_result(result)
    return result


def decide(app, thread_id: str, result: dict) -> None:
    """Людина в демо: скасування підтверджує, нове бронювання відхиляє."""
    while result["waiting"]:
        if any(call["name"] == "book_room" for call in result["waiting"]):
            print("[HUMAN] reject")
            result = reject(app, thread_id, "гість не підтвердив оплату")
        else:
            print("[HUMAN] approve")
            result = approve(app, thread_id)
        print_result(result)


def play(app, title: str, question: str, thread_id: str) -> None:
    """Сценарій від запиту до відповіді: за людину вирішує decide()."""
    decide(app, thread_id, start(app, title, question, thread_id))


def print_decisions() -> None:
    """Рішення replanner у кожному сценарії, взяті з траєкторії."""
    print("\n=== Рішення replanner ===")
    for run in logger.runs:
        decisions = [
            step["output"].split(":")[0]
            for step in run["trajectory"]
            if step["node"] == "replanner"
        ]
        print(f"{run['thread_id']:<12}{decisions}")


if __name__ == "__main__":
    app = open_agent()

    play(app, "План із кількох кроків", PLAN_QUESTION, "plan-demo")
    play(app, "Запит з умовою: люкс зайнятий", IF_QUESTION, "plan-if")
    play(app, "Бронювання зайнятого люкса", BUSY_QUESTION, "plan-busy")

    start(
        app,
        "Збій після першого кроку і відновлення",
        CRASH_QUESTION,
        "plan-crash",
        stop_after="executor",
    )
    app = open_agent()
    print("[RESTART] граф відкрито заново, стан читається з файлу")
    print_state(app, "plan-crash")
    print_result(resume(app, "plan-crash"))

    play(app, "Ризикові дії в плані", HITL_QUESTION, "plan-hitl")

    print_decisions()
    print()
    logger.save(str(TRAJECTORY_DIR / "trajectory_plan.json"), append=False)
