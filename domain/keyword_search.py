"""Запасний пошук у базі знань за збігом слів: без ембедингів і ChromaDB.

Агент викликає його сам, коли search_knowledge повертає помилку.
"""

import math
import re

from langchain_core.tools import tool

from domain.knowledge import DOCUMENTS, TOP_K, SearchKnowledgeInput
from domain.tools import ok, validation_error

STEM_LENGTH = 5  # перші літери слова: 'собакою' і 'собаки' -> 'собак'
NOTE = "запасний пошук за збігом слів: результат може бути неповним"


def stems(text: str) -> set[str]:
    """Початки слів тексту; слова, коротші за 3 літери, відкидаються."""
    words = re.findall(r"[а-яіїєґa-z0-9]+", text.lower())
    return {word[:STEM_LENGTH] for word in words if len(word) >= 3}


def keyword_search(query: str, top_k: int = TOP_K) -> list[str]:
    """Документи зі словами із запиту; рідкісні слова важать більше."""
    doc_stems = [stems(doc) for doc in DOCUMENTS]
    scored = []
    for index, words in enumerate(doc_stems):
        score = 0.0
        for word in stems(query) & words:
            frequency = sum(word in other for other in doc_stems)
            score += math.log(len(DOCUMENTS) / frequency) + 0.1
        if score > 0:
            scored.append((score, index))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [DOCUMENTS[index] for _, index in scored[:top_k]]


@tool(args_schema=SearchKnowledgeInput)
def search_knowledge_keywords(query: str) -> str:
    """Запасний пошук правил готелю за збігом слів (моделі не видно)."""
    documents = keyword_search(query)
    return ok({"query": query, "note": NOTE, "documents": documents})


search_knowledge_keywords.handle_validation_error = validation_error
