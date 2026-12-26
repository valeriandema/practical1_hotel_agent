"""Налаштування агента: шляхи до файлів, модель і checkpointer."""

import os
import sqlite3
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver

from agents.safety import TIMEOUT_SECONDS

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")  # ключ OpenAI і назва моделі

DB_PATH = BASE_DIR / "agent_state.db"  # стан сесій (SqliteSaver)
TRAJECTORY_DIR = BASE_DIR / "trajectories"  # JSON-журнали запусків
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4.1-mini")


def get_llm() -> ChatOpenAI:
    """Чат-модель OpenAI; temperature=0 - стабільніші відповіді."""
    return ChatOpenAI(model=LLM_MODEL, temperature=0, timeout=TIMEOUT_SECONDS)


def get_checkpointer(path: Path = DB_PATH) -> SqliteSaver:
    """SqliteSaver у файлі: стан графа переживає перезапуск програми."""
    conn = sqlite3.connect(path, check_same_thread=False)
    return SqliteSaver(conn)
