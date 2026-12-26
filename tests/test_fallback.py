"""Тести fallback: запасний пошук за словами, коли база знань недоступна.

Запуск: pytest tests/test_fallback.py -v
"""

import json

import pytest

from agents.agent_tools import run_tool
from agents.react_agent import build_react_agent
from agents.session import ask
from domain import knowledge
from domain.keyword_search import keyword_search
from fake_llm import ScriptedLLM, ai, tool_call, tool_results

BREAKFAST = "Сніданок: з 7:00 до 10:30."


class FakeCollection:
    """Колекція ChromaDB, яка на будь-який запит знаходить один документ."""

    def query(self, query_texts: list, n_results: int) -> dict:
        return {"documents": [[BREAKFAST]]}


@pytest.fixture
def broken_base(monkeypatch):
    """База знань недоступна: ChromaDB не відкривається."""

    def broken_collection():
        raise ConnectionError("ChromaDB недоступна")

    monkeypatch.setattr(knowledge, "get_collection", broken_collection)


def search(query: str) -> dict:
    """Пошук у базі знань так, як його виконує агент."""
    return json.loads(run_tool("search_knowledge", {"query": query}))


def test_keyword_search_matches_word_forms():
    # у документі 'собаки', у запиті 'собакою'
    documents = keyword_search("чи можна приїхати з собакою")
    assert documents[0].startswith("Тварини:")
    assert len(documents) <= knowledge.TOP_K


def test_keyword_search_finds_nothing_for_unknown_words():
    assert keyword_search("абракадабра") == []


def test_spare_tool_is_used_when_base_is_broken(broken_base, capsys):
    result = search("чи можна приїхати з собакою")
    assert result["status"] == "success"
    assert result["data"]["documents"][0].startswith("Тварини:")
    assert "запасний пошук" in result["data"]["note"]
    printed = capsys.readouterr().out
    assert (
        "[FALLBACK] search_knowledge -> search_knowledge_keywords" in printed
    )
    assert "ChromaDB недоступна" in printed


def test_spare_tool_is_not_used_when_base_works(monkeypatch, capsys):
    monkeypatch.setattr(knowledge, "get_collection", FakeCollection)
    result = search("до котрої сніданок")
    assert result["data"]["documents"] == [BREAKFAST]
    assert "note" not in result["data"]
    assert "[FALLBACK]" not in capsys.readouterr().out


def test_invalid_query_returns_first_error(broken_base, capsys):
    # запасний інструмент відхиляє той самий запит: помилка йде моделі
    result = search("a")
    assert result["status"] == "error"
    assert "Помилка валідації" in result["error"]
    assert "[FALLBACK]" not in capsys.readouterr().out


def test_tool_without_spare_returns_its_error(capsys):
    args = {"booking_id": "HB-000000"}
    result = json.loads(run_tool("calculate_refund", args))
    assert result["status"] == "error"
    assert "[FALLBACK]" not in capsys.readouterr().out


def test_agent_gets_documents_from_spare_tool(broken_base):
    call = tool_call("search_knowledge", query="чи можна з собакою")
    llm = ScriptedLLM([ai("", call), ai("З собакою можна в стандарт.")])
    result = ask(build_react_agent(llm), "Чи можна з собакою?", "guest-1")

    [found] = tool_results(result)
    assert found["data"]["documents"][0].startswith("Тварини:")
    # модель отримала документи і відповіла гостю
    assert "Тварини:" in llm.calls[1][-1].content
    assert result["messages"][-1].content == "З собакою можна в стандарт."
