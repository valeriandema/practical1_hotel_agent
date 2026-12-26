"""Набір інструментів агента і їх виконання за назвою."""

import json

from domain.keyword_search import search_knowledge_keywords
from domain.knowledge import search_knowledge
from domain.tools import RISKY_TOOL_NAMES, TOOLS, fail

# Інструменти агента: дані готелю, ризикові дії і пошук у базі знань
AGENT_TOOLS = TOOLS + [search_knowledge]
TOOLS_BY_NAME = {t.name: t for t in AGENT_TOOLS}
# Fallback: запасний інструмент викликається сам, якщо основний дав помилку
FALLBACK_TOOLS = {"search_knowledge": search_knowledge_keywords}


def is_risky(call: dict) -> bool:
    """Чи потребує виклик інструмента підтвердження людиною."""
    return call["name"] in RISKY_TOOL_NAMES


def invoke_tool(tool, name: str, args: dict) -> str:
    """Викликає інструмент; помилку не кидає, а повертає як JSON."""
    if tool is None:
        return fail(f"Інструмента '{name}' не існує")
    try:
        return tool.invoke(args)
    except Exception as error:
        return fail(f"Помилка інструмента {name}: {error}")


def error_of(result: str) -> str:
    """Текст помилки з відповіді інструмента або "", якщо помилки немає."""
    return json.loads(result).get("error", "")


def run_tool(name: str, args: dict) -> str:
    """Виконує інструмент; після помилки пробує його запасний варіант."""
    result = invoke_tool(TOOLS_BY_NAME.get(name), name, args)
    spare = FALLBACK_TOOLS.get(name)
    if spare and error_of(result):
        spare_result = invoke_tool(spare, spare.name, args)
        # якщо не допоміг і запасний, модель отримує першу помилку
        if not error_of(spare_result):
            print(f"[FALLBACK] {name} -> {spare.name}: {error_of(result)}")
            return spare_result
    return result
