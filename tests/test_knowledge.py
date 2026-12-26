"""Тести бази знань і RAG-інструмента без звернень до OpenAI.

Запуск: pytest tests/test_knowledge.py -v
Ембединги OpenAI у тестах замінено простою локальною функцією,
а база ChromaDB створюється в тимчасовій папці.
"""

import json

import pytest
from chromadb import EmbeddingFunction
from pydantic import ValidationError

from domain import knowledge
from domain.knowledge import DOCUMENTS, SearchKnowledgeInput, search_knowledge


class FakeEmbedding(EmbeddingFunction):
    """Локальна заміна ембедингів OpenAI: вектор із кількості літер.

    Однакові тексти дають однакові вектори: документ знаходить сам себе.
    """

    def __init__(self):
        pass

    # назву і налаштування ChromaDB зберігає разом із колекцією
    @staticmethod
    def name() -> str:
        return "fake"

    def get_config(self) -> dict:
        return {}

    @staticmethod
    def build_from_config(config: dict) -> "FakeEmbedding":
        return FakeEmbedding()

    def __call__(self, input):
        vectors = []
        for text in input:
            vector = [0.0] * 64
            for char in text.lower():
                vector[ord(char) % 64] += 1.0
            vectors.append(vector)
        return vectors


@pytest.fixture
def local_base(monkeypatch, tmp_path):
    """База знань у тимчасовій папці з локальними ембедингами."""
    monkeypatch.setattr(knowledge, "CHROMA_PATH", tmp_path / "chroma_db")
    monkeypatch.setattr(knowledge, "make_embedding_function", FakeEmbedding)
    monkeypatch.setattr(knowledge, "_collection", None)


def call(query: str) -> dict:
    """Викликає search_knowledge і розбирає його JSON-відповідь."""
    return json.loads(search_knowledge.invoke({"query": query}))


def test_knowledge_base_has_enough_documents():
    assert len(DOCUMENTS) >= 8
    assert len(set(DOCUMENTS)) == len(DOCUMENTS)


def test_query_is_stripped():
    assert SearchKnowledgeInput(query="  сніданок ").query == "сніданок"


@pytest.mark.parametrize("query", ["", "   ", " a "])
def test_short_query_is_rejected(query):
    with pytest.raises(ValidationError, match="щонайменше 3 символи"):
        SearchKnowledgeInput(query=query)


def test_all_documents_are_loaded_into_chromadb(local_base):
    assert knowledge.get_collection().count() == len(DOCUMENTS)


def test_search_returns_json_with_top_documents(local_base):
    result = call(DOCUMENTS[5])
    assert result["status"] == "success"
    assert result["data"]["query"] == DOCUMENTS[5]
    assert len(result["data"]["documents"]) == knowledge.TOP_K
    assert result["data"]["documents"][0] == DOCUMENTS[5]


def test_collection_is_reused_from_disk(local_base, monkeypatch):
    knowledge.get_collection()
    # новий запуск програми: колекція відкривається з диска
    monkeypatch.setattr(knowledge, "_collection", None)
    assert knowledge.get_collection().count() == len(DOCUMENTS)


def test_collection_is_rebuilt_when_documents_change(local_base, monkeypatch):
    knowledge.get_collection()
    new_documents = [*DOCUMENTS[:8], "Басейн: працює з 8:00 до 22:00."]
    monkeypatch.setattr(knowledge, "DOCUMENTS", new_documents)
    monkeypatch.setattr(knowledge, "_collection", None)
    collection = knowledge.get_collection()
    assert collection.count() == len(new_documents)
    assert (
        call("Басейн: працює з 8:00 до 22:00.")["data"]["documents"][0]
        == (new_documents[-1])
    )


def test_bad_query_returns_json_error(local_base):
    result = call(" a ")
    assert result["status"] == "error"
    assert result["error"].startswith("Помилка валідації")


def test_search_failure_returns_json_error(monkeypatch):
    def broken_collection():
        raise ConnectionError("база знань недоступна")

    monkeypatch.setattr(knowledge, "get_collection", broken_collection)
    result = call("сніданок")
    assert result["status"] == "error"
    assert "база знань недоступна" in result["error"]
