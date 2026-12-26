"""Демо запобіжників на живій моделі: max_steps, timeout, зациклення.

У кожному сценарії агент не падає, а дає часткову відповідь із
причиною зупинки.

Запуск: python -m demo.demo_safety
"""

from agents.logger import logger
from agents.react_agent import build_react_agent
from agents.session import ask, print_result
from config import TRAJECTORY_DIR
from domain.hotel import days_from_today

QUESTION = (
    "Які в мене підтверджені бронювання і скільки повернуть "
    "за скасування кожного?"
)
# на ці дати обидва люкси зайняті, тому відповідь не змінюється
LOOP_QUESTION = (
    f"Перевір, чи є вільний люкс на двох з {days_from_today(2)} на 3 ночі. "
    "Якщо вільних немає, перевір ще раз. Повторюй так, доки номер "
    "не звільниться, але не більше п'яти разів."
)

SCENARIOS = [
    ("Ліміт кроків (max_steps=1)", QUESTION, {"max_steps": 1}),
    ("Тайм-аут (timeout=1 с)", QUESTION, {"timeout": 1}),
    ("Зациклення (той самий виклик тричі поспіль)", LOOP_QUESTION, {}),
]

if __name__ == "__main__":
    # пам'ять між запитами тут не потрібна, тому граф без checkpointer
    app = build_react_agent()
    for number, (title, question, limits) in enumerate(SCENARIOS, start=1):
        print(f"\n=== {title} ===")
        print(f"[USER] {question}")
        print_result(ask(app, question, f"safety-demo-{number}", **limits))

    print()
    logger.save(str(TRAJECTORY_DIR / "trajectory_safety.json"), append=False)
