"""Сесія агента (thread_id у checkpointer): запит, рішення людини, стан.

Функції однакові для ReAct і Plan-and-Execute.
"""

from agents.hitl import (
    describe_call,
    record_decision,
    refuse_calls,
    waiting_calls,
)
from agents.logger import logger
from agents.react_agent import make_config, new_request
from agents.safety import MAX_STEPS, TIMEOUT_SECONDS


def run_graph(app, request, thread_id: str, stop_after: str = "") -> dict:
    """Запускає граф (request=None - продовжує) і повертає стан сесії.

    До стану додаються next (наступний вузол, якщо запит не завершено)
    і waiting (ризикові дії, які чекають рішення людини).
    """
    config = make_config(thread_id)
    for update in app.stream(request, config, stream_mode="updates"):
        if stop_after in update:
            # обрив, ніби процес упав: виконане вже лежить у checkpoint
            print(f"[CRASH] виконання обірвано після вузла {stop_after}")
            break
    snapshot = app.get_state(config)
    waiting = waiting_calls(app, thread_id)
    return {**snapshot.values, "next": snapshot.next, "waiting": waiting}


def ask(
    app,
    question: str,
    thread_id: str,
    max_steps: int = MAX_STEPS,
    timeout: float = TIMEOUT_SECONDS,
    stop_after: str = "",
) -> dict:
    """Ставить агенту запитання в сесії; повертає стан сесії.

    stop_after - назва вузла, після якого виконання обривається:
    так демонструється відновлення після збою.
    """
    if app.get_state(make_config(thread_id)).next:
        # нове запитання не можна дописати посеред незавершеного запиту
        raise RuntimeError(
            f"У сесії {thread_id} є незавершений запит: спершу "
            "approve(), reject() або resume()"
        )
    logger.start_run(question, thread_id, agent=app.name)
    request = new_request(question, max_steps, timeout)
    return run_graph(app, request, thread_id, stop_after)


def resume(app, thread_id: str) -> dict:
    """Продовжує обірваний запит з останнього checkpoint."""
    if waiting_calls(app, thread_id):
        raise RuntimeError(
            f"Сесія {thread_id} чекає рішення людини: approve() або reject()"
        )
    if not app.get_state(make_config(thread_id)).next:
        raise RuntimeError(f"У сесії {thread_id} немає обірваного запиту")
    return run_graph(app, None, thread_id)


def approve(app, thread_id: str) -> dict:
    """Підтверджує ризикові дії: граф виконує їх і працює далі."""
    record_decision(app, thread_id, "підтверджено")
    return run_graph(app, None, thread_id)


def reject(app, thread_id: str, reason: str) -> dict:
    """Відхиляє ризикові дії: замість результату модель отримує відмову."""
    refuse_calls(app, thread_id, reason)
    return run_graph(app, None, thread_id)


def print_result(result: dict) -> None:
    """Друкує відповідь агента або те, чому запит ще не завершено."""
    for call in result["waiting"]:
        print(f"[WAITING_APPROVAL] {describe_call(call)}")
    if result["waiting"]:
        return
    if result["next"]:
        print(f"[UNFINISHED] запит обірвано перед вузлом {result['next'][0]}")
        return
    print(f"[FINAL_ANSWER] {result['messages'][-1].content}")
    if result["stop_reason"]:
        print(f"[STOP_REASON] {result['stop_reason']}")
    print(f"[STEPS] {result['step_count']}")


def print_state(app, thread_id: str) -> None:
    """Друкує знімок стану сесії з checkpointer (get_state)."""
    snapshot = app.get_state(make_config(thread_id))
    if not snapshot.values:
        print(f"[STATE] сесії {thread_id} немає")
        return

    values = snapshot.values
    checkpoint_id = snapshot.config["configurable"]["checkpoint_id"]
    print(f"[STATE] thread_id: {thread_id}")
    print(f"[STATE] checkpoint_id: {checkpoint_id}")
    print(f"[STATE] збережено: {snapshot.created_at}")
    print(f"[STATE] наступний вузол: {snapshot.next or 'немає'}")
    print(f"[STATE] кроків останнього запиту: {values['step_count']}")
    print(f"[STATE] повідомлень в історії: {len(values['messages'])}")
    for message in values["messages"]:
        calls = [c["name"] for c in getattr(message, "tool_calls", [])]
        text = message.content or f"виклики інструментів: {calls}"
        # довгі відповіді показуються одним коротким рядком
        print(f"    {message.type}: {' '.join(text.split())[:70]}")
    # план є лише в стані Plan-and-Execute
    for step, _ in values.get("past_steps", []):
        print(f"    [x] {step}")
    for step in values.get("plan", []):
        print(f"    [ ] {step}")
