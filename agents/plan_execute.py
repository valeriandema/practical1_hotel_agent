"""Plan-and-Execute агент асистента гостя готелю на LangGraph.

Вузли графа:
  planner   -- складає план запиту (structured output, модель Plan);
  executor  -- виконує один крок плану ReAct-агентом (react_agent.py);
  replanner -- після кроку вирішує: далі, змінити план чи завершити
               (structured output, модель ReplanDecision);
  finalize  -- складає відповідь гостю з результатів кроків.
"""

import time
from functools import partial

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from agents.agent_tools import AGENT_TOOLS
from agents.logger import logger
from agents.plan_schemas import MAX_PLAN_STEPS, Plan, ReplanDecision
from agents.prompts import (
    FINAL_PROMPT,
    REPLANNER_PROMPT,
    STEP_PROMPT,
    STOPPED_PROMPT,
    describe_tools,
    planner_prompt,
)
from agents.react_agent import (
    AgentState,
    build_react_agent,
    get_thread_id,
    new_request,
    time_with_node,
)
from agents.safety import MAX_STEPS, check_limits
from config import get_llm


class PlanState(AgentState):
    """Стан Plan-and-Execute: поля стану ReAct, план і виконані кроки.

    messages тут - діалог сесії (запити гостя і фінальні відповіді),
    step_count - виконані кроки плану, max_steps - їх ліміт.
    """

    plan: list[str]  # кроки, які ще треба виконати
    past_steps: list[list[str]]  # виконані кроки запиту: [крок, результат]


def last_request(messages: list) -> str:
    """Останній запит гостя в сесії."""
    return [m for m in messages if isinstance(m, HumanMessage)][-1].content


def format_results(past_steps: list) -> str:
    """Виконані кроки з результатами: текст для промптів."""
    lines = [
        f"{number}. {step} -> {result}"
        for number, (step, result) in enumerate(past_steps, start=1)
    ]
    return "\n".join(lines) or "(ще немає)"


def limits_reason(state: PlanState, started: float) -> str:
    """Причина зупинки за лімітом кроків плану чи часом або ""."""
    return check_limits(
        state["step_count"],
        time_with_node(state, started),
        state["max_steps"],
        state["timeout"],
    )


def planner_node(state: PlanState, config: RunnableConfig, llm) -> dict:
    """Вузол planner: складає план останнього запиту гостя."""
    started = time.monotonic()
    prompt = planner_prompt(AGENT_TOOLS, MAX_PLAN_STEPS)
    plan = llm.invoke([SystemMessage(prompt)] + state["messages"])
    print(f"[GOAL] {plan.goal}")
    for number, step in enumerate(plan.steps, start=1):
        print(f"[PLAN] {number}. {step}")
    logger.log_step(
        get_thread_id(config),
        "planner",
        last_request(state["messages"]),
        f"{plan.goal} | План: {plan.steps}",
    )
    return {
        "plan": plan.steps,
        "past_steps": [],
        "time_spent": time_with_node(state, started),
        "stop_reason": limits_reason(state, started),
    }


def executor_node(state: PlanState, config: RunnableConfig, react) -> dict:
    """Вузол executor: виконує поточний крок плану ReAct-агентом."""
    started = time.monotonic()
    step = state["plan"][0]
    print(f"[STEP {state['step_count'] + 1}] {step}")
    task = STEP_PROMPT.format(
        request=last_request(state["messages"]),
        results=format_results(state["past_steps"]),
        step=step,
    )
    time_left = state["timeout"] - state["time_spent"]
    # пауза перед ризиковою дією зупиняє і цей граф; після рішення людини
    # вузол запускається знову, а ReAct продовжує зі свого checkpoint
    result = react.invoke(new_request(task, MAX_STEPS, time_left))
    answer = result["messages"][-1].content
    print(f"[STEP_RESULT] {answer[:200]}")
    logger.log_step(get_thread_id(config), "executor", step, answer)
    return {
        "plan": state["plan"][1:],
        "past_steps": state["past_steps"] + [[step, answer]],
        "step_count": state["step_count"] + 1,
        "time_spent": time_with_node(state, started),
    }


def replanner_node(state: PlanState, config: RunnableConfig, llm) -> dict:
    """Вузол replanner: після кроку вирішує, що робити далі."""
    started = time.monotonic()
    if not state["plan"]:
        return {}  # план виконано: далі лише відповідь гостю
    reason = limits_reason(state, started)
    if reason:
        return {"stop_reason": reason}

    prompt = REPLANNER_PROMPT.format(
        request=last_request(state["messages"]),
        results=format_results(state["past_steps"]),
        remaining="\n".join(f"- {step}" for step in state["plan"]),
        tools=describe_tools(AGENT_TOOLS),
    )
    decision = llm.invoke([HumanMessage(prompt)])
    print(f"[REPLAN] {decision.action}: {decision.reasoning}")
    logger.log_step(
        get_thread_id(config),
        "replanner",
        f"Залишились кроки: {state['plan']}",
        f"{decision.action}: {decision.reasoning}",
    )
    update = {"time_spent": time_with_node(state, started)}
    if decision.action == "finish":
        return {**update, "plan": []}
    if decision.action == "replan":
        for number, step in enumerate(decision.updated_steps, start=1):
            print(f"[NEW_PLAN] {number}. {step}")
        return {**update, "plan": decision.updated_steps}
    return update


def finalize_node(state: PlanState, config: RunnableConfig, llm) -> dict:
    """Вузол finalize: складає відповідь гостю з результатів кроків."""
    started = time.monotonic()
    reason = state["stop_reason"]
    prompt = FINAL_PROMPT.format(
        request=last_request(state["messages"]),
        results=format_results(state["past_steps"]),
    )
    if reason:
        # запобіжник зупинив роботу: відповідь буде частковою
        print(f"[STOPPED] {reason}")
        prompt += "\n\n" + STOPPED_PROMPT.format(reason=reason)
    answer = llm.invoke([HumanMessage(prompt)])
    logger.log_step(
        get_thread_id(config),
        "finalize",
        reason or "складання відповіді",
        answer.content,
    )
    return {
        "messages": [AIMessage(answer.content)],
        "time_spent": time_with_node(state, started),
    }


def next_node(state: PlanState) -> str:
    """Router: виконувати наступний крок плану чи складати відповідь."""
    if state["plan"] and not state["stop_reason"]:
        return "executor"
    return "finalize"


def build_plan_execute_agent(llm=None, checkpointer=None):
    """Збирає граф Plan-and-Execute; кроки плану виконує ReAct-агент."""
    llm = llm or get_llm()
    react = build_react_agent(llm, subgraph=True)
    planner_llm = llm.with_structured_output(Plan)
    replanner_llm = llm.with_structured_output(ReplanDecision)

    def executor(state: PlanState, config: RunnableConfig) -> dict:
        # замикання, а не partial: лише так LangGraph бачить вкладений
        # граф і показує його стан у get_state(subgraphs=True)
        return executor_node(state, config, react)

    graph = StateGraph(PlanState)
    graph.add_node("planner", partial(planner_node, llm=planner_llm))
    graph.add_node("executor", executor)
    graph.add_node("replanner", partial(replanner_node, llm=replanner_llm))
    graph.add_node("finalize", partial(finalize_node, llm=llm))
    graph.add_edge(START, "planner")
    graph.add_conditional_edges("planner", next_node, ["executor", "finalize"])
    graph.add_edge("executor", "replanner")
    graph.add_conditional_edges(
        "replanner", next_node, ["executor", "finalize"]
    )
    graph.add_edge("finalize", END)
    return graph.compile(
        checkpointer=checkpointer or InMemorySaver(),
        name="plan_execute",
    )
