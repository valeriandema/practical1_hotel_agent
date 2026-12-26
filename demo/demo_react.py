"""Демо ReAct-агента на живій моделі: цикл, пошук у базі знань, пам'ять.

Після першого запиту граф відкривається заново: агент пам'ятає
розмову, бо стан лежить у agent_state.db.

Запуск: python -m demo.demo_react
"""

from agents.logger import logger
from agents.react_agent import build_react_agent
from agents.session import ask, print_result, print_state
from config import DB_PATH, TRAJECTORY_DIR, get_checkpointer
from domain.hotel import days_from_today

THREAD_ID = "react-demo"

FIRST_QUESTION = "Які в мене підтверджені бронювання?"
NEXT_QUESTIONS = [
    "Скільки мені повернуть, якщо я скасую кожне з них?",
    "Чи можна приїхати з собакою і о котрій годині заселення?",
    f"Чи є вільний комфорт на двох з {days_from_today(20)} на 3 ночі "
    "зі сніданком і скільки це коштує?",
]


def open_agent():
    """Відкриває агента з новим підключенням до файлу стану."""
    return build_react_agent(checkpointer=get_checkpointer())


def show(app, question: str) -> None:
    """Ставить агенту запитання в сесії демо і друкує відповідь."""
    print(f"\n[USER] {question}")
    print_result(ask(app, question, THREAD_ID))


if __name__ == "__main__":
    app = open_agent()
    # демо починає нову сесію, а не продовжує попередню
    app.checkpointer.delete_thread(THREAD_ID)
    show(app, FIRST_QUESTION)

    print(f"\n[RESTART] граф відкрито заново, стан читається з {DB_PATH.name}")
    app = open_agent()
    for question in NEXT_QUESTIONS:
        show(app, question)

    print("\n=== Знімок стану сесії (get_state) ===")
    print_state(app, THREAD_ID)

    print()
    logger.save(str(TRAJECTORY_DIR / "trajectory.json"), append=False)
