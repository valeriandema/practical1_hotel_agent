"""ReAct-агент асистента гостя готелю на LangGraph.

Вузли графа:
  agent          -- LLM вирішує, викликати інструмент чи відповісти;
  tools          -- виконання інструментів на читання;
  risky_tools    -- ризикові дії: перед вузлом граф чекає на людину;
  partial_answer -- часткова відповідь, якщо спрацював запобіжник.
"""

import time
from functools import partial
from typing import Annotated, TypedDict

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph

from agents.agent_tools import AGENT_TOOLS, is_risky, run_tool
from agents.logger import logger
from agents.prompts import STOPPED_PROMPT, system_prompt
from agents.safety import MAX_STEPS, TIMEOUT_SECONDS, check_limits, find_loop
from config import get_llm


class AgentState(TypedDict):
    """Стан графа: зберігається в checkpoint після кожного вузла."""

    messages: Annotated[list, add_messages]  # історія всієї сесії
    step_count: int  # викликів LLM у поточному запиті
    time_spent: float  # секунд роботи над поточним запитом
    max_steps: int
    timeout: float
    stop_reason: str  # причина зупинки запобіжником, "" - не спрацював


def new_request(
    question: str,
    max_steps: int = MAX_STEPS,
    timeout: float = TIMEOUT_SECONDS,
) -> dict:
    """Вхід графа для нового запиту: лічильники запобіжників з нуля."""
    return {
        "messages": [HumanMessage(question)],
        "step_count": 0,
        "time_spent": 0.0,
        "max_steps": max_steps,
        "timeout": timeout,
        "stop_reason": "",
    }


def make_config(thread_id: str) -> dict:
    """Налаштування запуску графа: до якої сесії належить запит."""
    return {"configurable": {"thread_id": thread_id}}


def get_thread_id(config: RunnableConfig) -> str:
    """Ідентифікатор сесії, у якій виконується граф."""
    return config.get("configurable", {}).get("thread_id", "")


def time_with_node(state: AgentState, started: float) -> float:
    """Час роботи над запитом разом із вузлом, що почався у started."""
    return state["time_spent"] + time.monotonic() - started


def current_steps(messages: list) -> list[list]:
    """Виклики інструментів на кожному кроці поточного запиту."""
    steps = []
    for message in messages:
        if isinstance(message, HumanMessage):
            steps = []  # попередні запити сесії не враховуються
        elif isinstance(message, AIMessage) and message.tool_calls:
            steps.append(message.tool_calls)
    return steps


def pending_calls(messages: list) -> list[dict]:
    """Виклики з останньої відповіді моделі, які ще не мають результату."""
    answered = set()
    for message in reversed(messages):
        if isinstance(message, ToolMessage):
            answered.add(message.tool_call_id)
        elif isinstance(message, AIMessage):
            return [c for c in message.tool_calls if c["id"] not in answered]
        else:
            break
    return []


def agent_node(state: AgentState, config: RunnableConfig, llm) -> dict:
    """Вузол agent (Reasoning): перевіряє запобіжники і викликає LLM."""
    started = time.monotonic()
    step_count, max_steps = state["step_count"], state["max_steps"]
    reason = check_limits(step_count, state["time_spent"], max_steps, state["timeout"])
    if reason:
        return {"stop_reason": reason}

    prompt = system_prompt(max_steps)
    response = llm.invoke([SystemMessage(prompt)] + state["messages"])
    incoming = state["messages"][-1].content
    logger.log_step(
        get_thread_id(config),
        "agent",
        incoming,
        response.content,
        response.tool_calls,
    )
    for call in response.tool_calls:
        print(f"[TOOL_CALL] {call['name']}({call['args']})")

    update = {
        "step_count": step_count + 1,
        "time_spent": time_with_node(state, started),
    }
    steps = current_steps(state["messages"]) + [response.tool_calls]
    looped_tool = find_loop(steps)
    if looped_tool:
        # відповідь із повторним викликом в історію не потрапляє
        reason = f"виявлено зациклення на виклику {looped_tool}"
        return {**update, "stop_reason": reason}
    return {**update, "messages": [response]}


def run_calls(
    state: AgentState, config: RunnableConfig, node: str, calls: list
) -> dict:
    """Виконує виклики інструментів і повертає їхні результати моделі."""
    started = time.monotonic()
    results = []
    for call in calls:
        content = run_tool(call["name"], call["args"])
        print(f"[TOOL_CALL_RESULT] {content[:200]}")
        results.append(
            ToolMessage(
                content=content,
                tool_call_id=call["id"],
                name=call["name"],
            )
        )

    called = "; ".join(f"{c['name']}({c['args']})" for c in calls)
    outputs = "\n".join(r.content for r in results)
    logger.log_step(get_thread_id(config), node, called, outputs, calls)
    return {
        "messages": results,
        "time_spent": time_with_node(state, started),
    }


def tool_node(state: AgentState, config: RunnableConfig) -> dict:
    """Вузол tools (Acting): виконує інструменти на читання."""
    calls = [c for c in pending_calls(state["messages"]) if not is_risky(c)]
    return run_calls(state, config, "tools", calls)


def risky_tool_node(state: AgentState, config: RunnableConfig) -> dict:
    """Вузол risky_tools: виконує ризикові дії, які підтвердила людина."""
    calls = pending_calls(state["messages"])
    return run_calls(state, config, "risky_tools", calls)


def partial_answer_node(state: AgentState, config: RunnableConfig, llm) -> dict:
    """Вузол partial_answer: відповідь без інструментів після зупинки."""
    reason = state["stop_reason"]
    print(f"[STOPPED] {reason}")
    prompt = STOPPED_PROMPT.format(reason=reason)
    system = SystemMessage(system_prompt(state["max_steps"]))
    history = [system] + state["messages"]
    answer = llm.invoke(history + [HumanMessage(prompt)])
    logger.log_step(get_thread_id(config), "partial_answer", prompt, answer.content)
    return {"messages": [AIMessage(answer.content)]}


def should_continue(state: AgentState) -> str:
    """Router: куди йти після вузла agent."""
    if state["stop_reason"]:
        return "partial_answer"
    calls = state["messages"][-1].tool_calls
    if not calls:
        return END
    if all(is_risky(call) for call in calls):
        return "risky_tools"
    return "tools"


def after_tools(state: AgentState) -> str:
    """Router після tools: ризикові виклики кроку ще чекають на людину."""
    return "risky_tools" if pending_calls(state["messages"]) else "agent"


def build_react_agent(
    llm=None, checkpointer=None, subgraph=False
) -> CompiledStateGraph:
    """Збирає граф ReAct-агента; у тестах llm - скриптована модель."""
    llm = llm or get_llm()
    llm_with_tools = llm.bind_tools(AGENT_TOOLS)

    graph = StateGraph(AgentState)
    graph.add_node("agent", partial(agent_node, llm=llm_with_tools))
    graph.add_node("tools", tool_node)
    graph.add_node("risky_tools", risky_tool_node)
    graph.add_node("partial_answer", partial(partial_answer_node, llm=llm))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        should_continue,
        ["tools", "risky_tools", "partial_answer", END],
    )
    graph.add_conditional_edges("tools", after_tools, ["risky_tools", "agent"])
    graph.add_edge("risky_tools", "agent")
    graph.add_edge("partial_answer", END)
    if not subgraph:
        # стан паузи зберігає checkpointer: якщо його не передано, стан
        # тримається в пам'яті; підграф бере сховище батьківського графа
        checkpointer = checkpointer or InMemorySaver()
    return graph.compile(
        checkpointer=checkpointer,
        interrupt_before=["risky_tools"],
        name="react",
    )
