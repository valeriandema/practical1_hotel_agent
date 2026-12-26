"""Порівняння ReAct і Plan-and-Execute на одній задачі.

Кожен агент виконує задачу RUNS разів у новій сесії. Для запуску рахую
виклики LLM та інструментів, кроки траєкторії, токени, час і якість
відповіді: скільки очікуваних фактів у ній є. Перед вимірюванням іде
один запуск для розігріву: перше з'єднання з OpenAI довше за наступні.

Запуск: python -m demo.demo_compare
"""

import io
import re
import time
from contextlib import redirect_stdout
from statistics import mean

from langchain_core.callbacks import get_usage_metadata_callback

from agents.logger import logger
from agents.plan_execute import build_plan_execute_agent
from agents.react_agent import build_react_agent
from agents.session import ask
from config import TRAJECTORY_DIR

RUNS = 3
TASK = (
    "Які в мене підтверджені бронювання, скільки повернуть за скасування "
    "кожного і чи можна в номер люкс із собакою?"
)
NO = r"(не можна|не дозвол|заборон)"
# Очікувані факти відповіді: назва факту і вираз, який його знаходить
FACTS = {
    "є бронювання HB-100001": r"hb-100001",
    "є бронювання HB-100002": r"hb-100002",
    "є бронювання HB-100003": r"hb-100003",
    "за HB-100001 повернуть 3600 грн": r"3600",
    "за HB-100002 повернуть 9800 грн": r"9800",
    "за HB-100003 не повернуть нічого": (
        r"не (буде )?поверн|не поверта|повернення (не|відсутн)"
        r"|без повернення|поверн\w*\W{0,3}0 ?грн"
    ),
    "у люкс із собакою не можна": (
        rf"люкс[^.!?\n]{{0,80}}{NO}|{NO}[^.!?\n]{{0,80}}люкс"
        r"|(лише|тільки)[^.!?\n]{0,60}стандарт[^.!?\n]{0,30}комфорт"
    ),
}
LLM_NODES = {"agent", "planner", "replanner", "finalize", "partial_answer"}
TOOL_NODES = {"tools", "risky_tools"}
ROWS = {
    "llm_calls": "Виклики LLM",
    "tool_calls": "Виклики інструментів",
    "steps": "Кроків у траєкторії",
    "tokens": "Токени (вхід + вихід)",
    "seconds": "Час, с",
    "facts": f"Якість: фактів із {len(FACTS)}",
}


def missing_facts(answer: str) -> list[str]:
    """Очікувані факти, яких немає у відповіді."""
    # '9 800' у відповіді читається як '9800'
    text = re.sub(r"(?<=\d)\s(?=\d{3}\b)", "", answer.lower())
    return [
        fact for fact, pattern in FACTS.items() if not re.search(pattern, text)
    ]


def measure(app, thread_id: str) -> dict:
    """Виконує задачу агентом у новій сесії; повертає показники запуску."""
    started = time.monotonic()
    with redirect_stdout(io.StringIO()), get_usage_metadata_callback() as use:
        result = ask(app, TASK, thread_id)
    seconds = time.monotonic() - started
    steps = logger.runs[-1]["trajectory"]
    tool_steps = [step for step in steps if step["node"] in TOOL_NODES]
    answer = result["messages"][-1].content
    missing = missing_facts(answer)
    return {
        "llm_calls": sum(step["node"] in LLM_NODES for step in steps),
        "tool_calls": sum(len(step["tool_calls"]) for step in tool_steps),
        "steps": len(steps),
        "tokens": sum(u["total_tokens"] for u in use.usage_metadata.values()),
        "seconds": seconds,
        "facts": len(FACTS) - len(missing),
        "missing": missing,
        "answer": answer,
    }


def main() -> None:
    """Порівнює агентів на TASK: запуски, таблиця середніх, відповіді."""
    print(f"[TASK] {TASK}")
    agents = {
        "ReAct": build_react_agent(),
        "Plan-and-Execute": build_plan_execute_agent(),
    }
    measure(agents["ReAct"], "compare-warmup")

    runs = {}
    for name, app in agents.items():
        print(f"\n=== {name}: {RUNS} запуски ===")
        runs[name] = []
        for number in range(1, RUNS + 1):
            run = measure(app, f"compare-{app.name}-{number}")
            runs[name].append(run)
            print(
                f"[RUN {number}] LLM: {run['llm_calls']}, "
                f"інструментів: {run['tool_calls']}, "
                f"кроків: {run['steps']}, токенів: {run['tokens']}, "
                f"час: {run['seconds']:.1f} с, фактів: {run['facts']}"
            )
            for fact in run["missing"]:
                print(f"    немає факту: {fact}")

    print(f"\n=== Середнє за {RUNS} запуски ===")
    react, plan = runs.values()
    header = f"{'Показник':<26}{'ReAct':>9}{'Plan-and-Execute':>19}"
    print(f"{header}{'P&E/ReAct':>11}")
    for key, title in ROWS.items():
        left = mean(run[key] for run in react)
        right = mean(run[key] for run in plan)
        print(f"{title:<26}{left:>9.1f}{right:>19.1f}{right / left:>11.1f}")

    for name in agents:
        print(f"\n=== Відповідь {name} (запуск 1) ===")
        print(runs[name][0]["answer"])

    print()
    path = TRAJECTORY_DIR / "trajectory_compare.json"
    logger.save(str(path), append=False)


if __name__ == "__main__":
    main()
