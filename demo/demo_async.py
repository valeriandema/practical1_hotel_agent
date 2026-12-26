"""Демо async-версії агента: AsyncSqliteSaver і ainvoke.

Три гості пишуть одночасно. Їхні запити виконуються спершу по черзі,
потім разом через asyncio.gather, і час порівнюється. Перед вимірюванням
іде один запит для розігріву: перше з'єднання з OpenAI довше за наступні.
Наприкінці ризикова дія зупиняється в async-версії, а підтверджує її
синхронна: стан обох лежить в одному agent_state.db.

Запуск: python -m demo.demo_async
"""

import asyncio
import io
import time
from contextlib import redirect_stdout

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from agents.async_session import ask_async
from agents.logger import logger
from agents.react_agent import build_react_agent
from agents.session import approve, print_result, print_state
from config import DB_PATH, TRAJECTORY_DIR, get_checkpointer
from domain.hotel import days_from_today

QUESTIONS = [
    "Які в мене підтверджені бронювання?",
    f"Чи є вільний комфорт на двох з {days_from_today(20)} на 3 ночі "
    "і скільки це коштує?",
    "Чи можна приїхати з собакою і о котрій годині заселення?",
]
RISKY_QUESTION = "Скасуй, будь ласка, бронювання HB-100001."


async def ask_all(app, prefix: str, together: bool) -> float:
    """Ставить запитання трьох гостей; повертає витрачений час у секундах."""
    threads = [f"{prefix}-{number}" for number in (1, 2, 3)]
    for thread_id in threads:
        await app.checkpointer.adelete_thread(thread_id)
    asks = [ask_async(app, q, t) for q, t in zip(QUESTIONS, threads)]
    started = time.monotonic()
    with redirect_stdout(io.StringIO()):  # кроки агентів є в траєкторії
        if together:
            results = await asyncio.gather(*asks)
        else:
            results = [await one for one in asks]
    seconds = time.monotonic() - started
    for question, result in zip(QUESTIONS, results):
        answer = " ".join(result["messages"][-1].content.split())
        print(f"[USER] {question}")
        print(f"[FINAL_ANSWER] {answer[:150]}")
    return seconds


async def run_async() -> None:
    """Сценарії async-версії: час по черзі й одночасно, ризикова дія."""
    async with AsyncSqliteSaver.from_conn_string(str(DB_PATH)) as saver:
        app = build_react_agent(checkpointer=saver)
        await saver.adelete_thread("async-warmup")
        with redirect_stdout(io.StringIO()):
            # розігрів: з'єднання з моделлю і відкриття бази знань
            await ask_async(app, QUESTIONS[2], "async-warmup")

        print("=== Запити трьох гостей по черзі ===")
        one_by_one = await ask_all(app, "async-queue", together=False)
        print("\n=== Ті самі запити одночасно (asyncio.gather) ===")
        together = await ask_all(app, "async-together", together=True)
        print(f"\n[TIME] по черзі: {one_by_one:.1f} с")
        print(f"[TIME] одночасно: {together:.1f} с")

        print("\n=== Ризикова дія в async-версії ===")
        await saver.adelete_thread("async-hitl")
        print(f"[USER] {RISKY_QUESTION}")
        print_result(await ask_async(app, RISKY_QUESTION, "async-hitl"))


def approve_in_sync() -> None:
    """Дію, що чекає в async-сесії, підтверджує синхронна версія."""
    print("\n[SYNC] рішення приймає синхронна версія: файл стану той самий")
    app = build_react_agent(checkpointer=get_checkpointer())
    print_state(app, "async-hitl")
    print("[HUMAN] approve")
    print_result(approve(app, "async-hitl"))

    print()
    path = TRAJECTORY_DIR / "trajectory_async.json"
    logger.save(str(path), append=False)


if __name__ == "__main__":
    asyncio.run(run_async())
    approve_in_sync()
