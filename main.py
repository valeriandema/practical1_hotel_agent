"""Командний рядок асистента гостя готелю.

Кожна команда - окремий запуск програми; стан сесії між запусками
зберігає agent_state.db.

  python main.py ask "Які в мене підтверджені бронювання?"
  python main.py ask "Скасуй бронювання HB-100001"
  python main.py state
  python main.py approve
  python main.py reject "гість передумав"
  python main.py resume
  python main.py ask "..." --agent plan --thread guest-2
"""

import argparse
import sys

from agents.hitl import describe_call, waiting_calls
from agents.logger import logger
from agents.plan_execute import build_plan_execute_agent
from agents.react_agent import build_react_agent
from agents.session import (
    approve,
    ask,
    print_result,
    print_state,
    reject,
    resume,
)
from config import TRAJECTORY_DIR, get_checkpointer

BUILDERS = {"react": build_react_agent, "plan": build_plan_execute_agent}
COMMANDS = ["ask", "state", "approve", "reject", "resume"]


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Розбирає команду, її текст і параметри сесії."""
    parser = argparse.ArgumentParser(description="Асистент гостя готелю")
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument(
        "text",
        nargs="?",
        default="",
        help="запитання для ask або причина для reject",
    )
    parser.add_argument(
        "--agent",
        choices=list(BUILDERS),
        default="react",
        help="react або plan (Plan-and-Execute)",
    )
    parser.add_argument("--thread", default="cli", help="назва сесії")
    args = parser.parse_args(argv)
    if args.command == "ask" and not args.text:
        parser.error("для ask потрібне запитання")
    return args


def run_command(app, args: argparse.Namespace, thread_id: str) -> dict:
    """Виконує команду, яка запускає граф; повертає стан сесії."""
    if args.command == "ask":
        return ask(app, args.text, thread_id)
    # сесія продовжується: у траєкторії цей запуск названо командою
    logger.start_run(args.command, thread_id, agent=app.name)
    if args.command == "approve":
        return approve(app, thread_id)
    if args.command == "reject":
        return reject(app, thread_id, args.text or "без пояснення")
    return resume(app, thread_id)


def main(argv: list[str] | None = None) -> None:
    """Виконує одну команду і зберігає її траєкторію."""
    args = parse_args(argv)
    saver = get_checkpointer()
    app = BUILDERS[args.agent](checkpointer=saver)
    # у двох агентів різний стан, тому сесії в них окремі
    thread_id = f"{args.agent}-{args.thread}"
    try:
        if args.command == "state":
            print_state(app, thread_id)
            for call in waiting_calls(app, thread_id):
                print(f"[WAITING_APPROVAL] {describe_call(call)}")
            return
        print_result(run_command(app, args, thread_id))
        logger.save(str(TRAJECTORY_DIR / "trajectory_cli.json"))
    except RuntimeError as error:
        sys.exit(f"[ERROR] {error}")
    finally:
        saver.conn.close()


if __name__ == "__main__":
    main()
