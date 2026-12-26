"""Візуалізація графів агентів: Mermaid-діаграми через draw_mermaid().

До LLM демо не звертається. Діаграму показує GitHub у блоці ```mermaid.

Запуск: python -m demo.demo_graphs
"""

from agents.plan_execute import build_plan_execute_agent
from agents.react_agent import build_react_agent

BUILDERS = {
    "ReAct": build_react_agent,
    "Plan-and-Execute": build_plan_execute_agent,
}


def main() -> None:
    """Друкує Mermaid-діаграми обох графів."""
    for title, build in BUILDERS.items():
        print(f"=== {title} ===")
        print(build().get_graph().draw_mermaid())


if __name__ == "__main__":
    main()
