"""Запобіжники агента: ліміт кроків, тайм-аут і пошук зациклення."""

import json

MAX_STEPS = 10  # викликів LLM на один запит
TIMEOUT_SECONDS = 120  # секунд роботи над одним запитом
MAX_REPEATS = 3  # однакових викликів інструмента поспіль


def check_limits(
    step_count: int,
    elapsed: float,
    max_steps: int = MAX_STEPS,
    timeout: float = TIMEOUT_SECONDS,
) -> str:
    """Причина зупинки (ліміт кроків чи тайм-аут) або "", якщо її немає."""
    if step_count >= max_steps:
        return f"досягнуто ліміт кроків ({max_steps})"
    if elapsed > timeout:
        return f"перевищено тайм-аут ({timeout} с)"
    return ""


def call_signature(call: dict) -> str:
    """Підпис виклику інструмента: назва та аргументи одним рядком."""
    arguments = json.dumps(call["args"], sort_keys=True, ensure_ascii=False)
    return f"{call['name']}:{arguments}"


def find_loop(steps: list[list], max_repeats: int = MAX_REPEATS) -> str:
    """Шукає виклик, що повторюється max_repeats кроків поспіль.

    Повертає назву інструмента або "". Однакові виклики в одному
    кроці - не коло: модель ще не бачила їхнього результату.
    """
    if len(steps) < max_repeats:
        return ""
    last_steps = [
        {call_signature(call) for call in step}
        for step in steps[-max_repeats:]
    ]
    for call in steps[-1]:
        if all(call_signature(call) in step for step in last_steps):
            return call["name"]
    return ""
