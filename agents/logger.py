"""Логер траєкторії агента: кроки кожного запиту зберігає у JSON."""

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

MAX_FIELD_LENGTH = 1000  # довші вхід і вихід кроку обрізаються


class TrajectoryLogger:
    """Збирає кроки запусків: start_run() -> log_step() -> save()."""

    def __init__(self):
        self.clear()

    def clear(self) -> None:
        """Забуває всі зібрані запуски."""
        self.runs: list[dict] = []
        # поточний запуск кожної сесії та його відмітки часу
        self.active: dict[str, dict] = {}

    def start_run(
        self, query: str, thread_id: str = "", agent: str = ""
    ) -> None:
        """Починає запис траєкторії нового запиту."""
        run = {
            "agent": agent,
            "query": query,
            "thread_id": thread_id,
            "total_steps": 0,
            "total_time_ms": 0,
            "trajectory": [],
        }
        now = time.monotonic()
        self.runs.append(run)
        self.active[thread_id] = {"run": run, "start": now, "last": now}

    def log_step(
        self,
        thread_id: str,
        node: str,
        input_data: str,
        output_data: str,
        tool_calls: list | None = None,
    ) -> None:
        """Додає крок до траєкторії поточного запуску сесії."""
        if thread_id not in self.active:
            # граф запустили напряму, без start_run()
            self.start_run("", thread_id)
        current = self.active[thread_id]
        run = current["run"]
        now = time.monotonic()
        elapsed_ms = int((now - current["start"]) * 1000)
        run["trajectory"].append(
            {
                "step": len(run["trajectory"]) + 1,
                "node": node,
                "input": str(input_data)[:MAX_FIELD_LENGTH],
                "output": str(output_data)[:MAX_FIELD_LENGTH],
                "tool_calls": tool_calls or [],
                "timestamp": datetime.now(tz=timezone.utc).isoformat(),
                "duration_ms": int((now - current["last"]) * 1000),
                "elapsed_ms": elapsed_ms,
            }
        )
        run["total_steps"] = len(run["trajectory"])
        run["total_time_ms"] = elapsed_ms
        current["last"] = now

    def save(self, filepath: str, append: bool = True) -> None:
        """Записує запуски у JSON-файл; append дописує до наявних."""
        runs = []
        if append and os.path.exists(filepath):
            with open(filepath, encoding="utf-8") as f:
                runs = json.load(f)
        runs.extend(self.runs)
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(runs, f, ensure_ascii=False, indent=2)
        shown = "/".join(Path(filepath).parts[-2:])  # папка і назва файлу
        print(f"Траєкторію збережено: {shown} (запусків: {len(runs)})")
        self.clear()


# один логер на всю програму: у нього пишуть вузли графа
logger = TrajectoryLogger()
