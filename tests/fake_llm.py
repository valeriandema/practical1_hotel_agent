"""Скриптована модель для тестів агента: без ключа і без мережі."""

import json
from itertools import count

from langchain_core.messages import AIMessage, ToolMessage

_call_ids = count(1)


def tool_call(name: str, **args) -> dict:
    """Виклик інструмента у форматі, в якому його повертає модель."""
    return {
        "name": name,
        "args": args,
        "id": f"call_{next(_call_ids)}",
        "type": "tool_call",
    }


def ai(content: str = "", *calls: dict) -> AIMessage:
    """Відповідь моделі: текст і (або) виклики інструментів."""
    return AIMessage(content=content, tool_calls=list(calls))


def tool_results(result: dict) -> list[dict]:
    """Результати інструментів з історії повідомлень, розібрані з JSON."""
    return [
        json.loads(message.content)
        for message in result["messages"]
        if isinstance(message, ToolMessage)
    ]


class ScriptedLLM:
    """Модель, яка по черзі повертає заготовлені відповіді."""

    def __init__(self, responses: list[AIMessage]):
        self.responses = list(responses)
        self.calls: list[list] = []  # повідомлення кожного виклику
        self.tool_names: list[str] = []  # інструменти з bind_tools

    def bind_tools(self, tools: list) -> "ScriptedLLM":
        """Як у справжньої моделі: повертає модель, що знає інструменти."""
        self.tool_names = [t.name for t in tools]
        return self

    def with_structured_output(self, schema) -> "StructuredLLM":
        """Як у справжньої моделі: відповіддю буде об'єкт schema."""
        return StructuredLLM(self, schema)

    def invoke(self, messages: list) -> AIMessage:
        """Повертає наступну відповідь зі скрипту."""
        self.calls.append(list(messages))
        if not self.responses:
            raise AssertionError("У скрипті більше немає відповідей")
        return self.responses.pop(0)


class StructuredLLM:
    """Скриптована модель, наступна відповідь якої має бути об'єктом schema."""

    def __init__(self, llm: ScriptedLLM, schema):
        self.llm = llm
        self.schema = schema

    def invoke(self, messages: list):
        """Повертає наступну відповідь і перевіряє її тип."""
        response = self.llm.invoke(messages)
        assert isinstance(response, self.schema), (
            f"Скрипт дав {type(response).__name__}, "
            f"а очікується {self.schema.__name__}"
        )
        return response
