"""Async-версія запиту до агента: AsyncSqliteSaver і ainvoke.

Граф той самий, що й у синхронній версії, але запити різних сесій
виконуються одночасно. Стан лежить у тому самому файлі, тому рішення
щодо ризикової дії приймають approve() і reject() із session.py.
"""

from agents.hitl import find_paused
from agents.logger import logger
from agents.react_agent import make_config, new_request, pending_calls
from agents.safety import MAX_STEPS, TIMEOUT_SECONDS


async def ask_async(
    app,
    question: str,
    thread_id: str,
    max_steps: int = MAX_STEPS,
    timeout: float = TIMEOUT_SECONDS,
) -> dict:
    """Async-версія ask(): ставить запитання і повертає стан сесії."""
    config = make_config(thread_id)
    if (await app.aget_state(config)).next:
        raise RuntimeError(
            f"У сесії {thread_id} є незавершений запит: спершу "
            "approve(), reject() або resume()"
        )
    logger.start_run(question, thread_id, agent=app.name)
    await app.ainvoke(new_request(question, max_steps, timeout), config)
    snapshot = await app.aget_state(config, subgraphs=True)
    paused = find_paused(snapshot)
    waiting = pending_calls(paused.values["messages"]) if paused else []
    return {**snapshot.values, "next": snapshot.next, "waiting": waiting}
