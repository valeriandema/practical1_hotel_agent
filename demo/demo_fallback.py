"""Демо fallback: база знань недоступна, агент шукає за збігом слів.

Якщо search_knowledge повертає помилку, агент сам викликає запасний
інструмент search_knowledge_keywords (agents/agent_tools.py).

Запуск: python -m demo.demo_fallback
"""

from unittest.mock import patch

from agents.logger import logger
from agents.react_agent import build_react_agent
from agents.session import ask, print_result
from config import TRAJECTORY_DIR
from domain import knowledge
from domain.keyword_search import keyword_search

QUESTION = "Чи можна приїхати з собакою і скільки коштує паркінг?"


def broken_collection():
    """Імітація збою: ChromaDB не відкривається."""
    raise ConnectionError("ChromaDB недоступна")


def main() -> None:
    """Якість запасного пошуку і відповідь агента без бази знань."""
    print("=== Запасний пошук на перевірочних запитах (без LLM) ===")
    found = 0
    for query, expected in knowledge.CHECK_QUERIES:
        topics = [doc.split(":")[0] for doc in keyword_search(query)]
        hit = any(topic.startswith(expected) for topic in topics)
        found += hit
        print(f"[{'OK' if hit else '--'}] {query}\n    -> {topics}")
    total = len(knowledge.CHECK_QUERIES)
    print(f"\nПотрібний документ знайдено у {found} з {total} запитів")

    print("\n=== Агент, коли база знань недоступна ===")
    print(f"[USER] {QUESTION}")
    # на час запиту ChromaDB «ламається», потім повертається на місце
    with patch.object(knowledge, "get_collection", broken_collection):
        print_result(ask(build_react_agent(), QUESTION, "fallback-demo"))

    print()
    path = TRAJECTORY_DIR / "trajectory_fallback.json"
    logger.save(str(path), append=False)


if __name__ == "__main__":
    main()
