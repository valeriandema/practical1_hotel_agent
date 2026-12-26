"""Схеми structured output для Plan-and-Execute: план і рішення replanner."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

MAX_PLAN_STEPS = 5  # найбільша кількість кроків в одному плані


def clean_steps(steps: list[str]) -> list[str]:
    """Прибирає порожні кроки й обрізає план до MAX_PLAN_STEPS."""
    steps = [step.strip() for step in steps if step.strip()]
    return steps[:MAX_PLAN_STEPS]


class Plan(BaseModel):
    """План виконання запиту гостя готелю."""

    goal: str = Field(description="Що потрібно гостю, одним реченням")
    steps: list[str] = Field(
        description="Кроки плану по порядку; кожен крок - одна конкретна дія"
    )

    @field_validator("steps")
    @classmethod
    def steps_are_clean(cls, v: list[str]) -> list[str]:
        """Прибирає порожні кроки й обрізає надто довгий план."""
        return clean_steps(v)


class ReplanDecision(BaseModel):
    """Рішення після виконаного кроку плану: що робити далі."""

    reasoning: str = Field(description="Коротке пояснення рішення")
    action: Literal["continue", "replan", "finish"] = Field(
        description=(
            "continue - виконати наступний крок плану; replan - замінити "
            "кроки, що залишились; finish - завершити роботу над запитом"
        )
    )
    updated_steps: list[str] = Field(
        description=(
            "Нові кроки замість тих, що залишились: лише для replan, "
            "в інших випадках порожній список"
        )
    )

    @field_validator("updated_steps")
    @classmethod
    def updated_steps_are_clean(cls, v: list[str]) -> list[str]:
        """Прибирає порожні кроки й обрізає надто довгий план."""
        return clean_steps(v)

    @model_validator(mode="after")
    def replan_needs_steps(self):
        """replan без нових кроків нічого не змінює, тому це continue."""
        if self.action == "replan" and not self.updated_steps:
            self.action = "continue"
        return self
