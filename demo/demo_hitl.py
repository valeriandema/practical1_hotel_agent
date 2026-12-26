"""Демо human-in-the-loop на живій моделі: підтвердження і відмова.

Перед ризиковою дією граф зупиняється, рішення ухвалює людина.
У третьому сценарії пауза переживає перезапуск графа: стан лежить
у agent_state.db.

Запуск: python -m demo.demo_hitl
"""

from agents.logger import logger
from agents.react_agent import build_react_agent
from agents.session import approve, ask, print_result, print_state, reject
from config import TRAJECTORY_DIR, get_checkpointer
from domain.hotel import days_from_today, find_booking, find_bookings

CANCEL_FREE = "Скасуй, будь ласка, бронювання HB-100001."
BOOK = (
    f"Забронюй комфорт на двох з {days_from_today(20)} на 2 ночі без сніданку."
)
CANCEL_PENALTY = "Скасуй бронювання HB-100002."


def open_agent():
    """Відкриває агента з новим підключенням до файлу стану."""
    return build_react_agent(checkpointer=get_checkpointer())


def start(app, title: str, question: str, thread_id: str) -> None:
    """Починає сценарій у новій сесії: агент доходить до ризикової дії."""
    print(f"\n=== {title} ===")
    app.checkpointer.delete_thread(thread_id)
    print(f"[USER] {question}")
    print_result(ask(app, question, thread_id))


if __name__ == "__main__":
    app = open_agent()

    start(app, "Approve: скасування без штрафу", CANCEL_FREE, "hitl-approve")
    print("[HUMAN] approve")
    print_result(approve(app, "hitl-approve"))
    print(f"[DATA] HB-100001: {find_booking('HB-100001')['status']}")

    start(app, "Reject: нове бронювання", BOOK, "hitl-reject")
    print("[HUMAN] reject")
    print_result(reject(app, "hitl-reject", "гість не підтвердив оплату"))
    print(f"[DATA] бронювань гостя: {len(find_bookings())}")

    start(app, "Пауза переживає перезапуск", CANCEL_PENALTY, "hitl-restart")
    app = open_agent()
    print("[RESTART] граф відкрито заново, сесія досі чекає рішення")
    print_state(app, "hitl-restart")
    print("[HUMAN] approve")
    print_result(approve(app, "hitl-restart"))
    print(f"[DATA] HB-100002: {find_booking('HB-100002')['status']}")

    print()
    logger.save(str(TRAJECTORY_DIR / "trajectory_hitl.json"), append=False)
