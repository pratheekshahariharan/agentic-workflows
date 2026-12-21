"""
Workflow 3: Real-Time Orchestrator-Workers (Live Research & Decision Brief)

Flow:
  1. Orchestrator (`MAIN_MODEL`) dynamically breaks a goal into 2-4 subtasks.
  2. Parallel Workers (`SMALL_MODEL`) run concurrently with real-time tools
     (`read_local_file`, `fetch_webpage`, `search_knowledge`, `calculate`, `get_current_time`).
  3. Synthesizer (`MAIN_MODEL`) streams the unified executive brief live.

Run:
  py orchestrator_workers.py
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from gemini_client import (
    MAIN_MODEL,
    SMALL_MODEL,
    TOOLS,
    chat_json,
    generate_text,
    prompt_choice_or_custom,
    run_tool_loop,
    stream_text,
)

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "analysis": {"type": "string"},
        "subtasks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "title": {"type": "string"},
                    "instructions": {"type": "string"},
                    "use_tools": {"type": "boolean"},
                },
                "required": ["id", "title", "instructions", "use_tools"],
            },
        },
    },
    "required": ["analysis", "subtasks"],
}

EXAMPLES: list[tuple[str, str]] = [
    (
        "Weekend Trip Planner + Budget Math (2-Day Bangalore Trip)",
        (
            "Plan a simple 2-day weekend trip to Bangalore: suggest 3 must-visit places, "
            "list 3 local foods to try, and calculate the total trip budget if hotel is "
            "$60/night for 2 nights and food/travel is $40/day for 2 days."
        ),
    ),
]


def plan_subtasks(task: str, max_subtasks: int = 4) -> dict[str, Any]:
    """Orchestrator dynamically decomposes a goal into parallel subtasks."""
    prompt = (
        f"You are an orchestrator planning work for parallel specialist workers.\n"
        f"Available worker tools: {', '.join(TOOLS.keys())}.\n"
        f"Decompose this task into 2 to {max_subtasks} non-overlapping subtasks.\n"
        "Set use_tools=true if the subtask needs file reading, webpage fetching, math, time, or knowledge lookup.\n\n"
        f"Task: {task}"
    )
    plan = chat_json(prompt, model=MAIN_MODEL, schema=PLAN_SCHEMA)
    if not isinstance(plan, dict) or not plan.get("subtasks"):
        return {
            "analysis": "Fallback single-worker plan",
            "subtasks": [{"id": "w1", "title": "Main Task", "instructions": task, "use_tools": True}],
        }
    plan["subtasks"] = plan["subtasks"][:max_subtasks]
    return plan


def run_worker(task: str, subtask: dict[str, Any], *, verbose: bool = True) -> dict[str, str]:
    """Execute one focused subtask using Gemini Flash Lite."""
    system = (
        "You are a fast, focused worker agent. Complete ONLY your assigned subtask "
        "concisely (3-5 crisp bullets or 1 short paragraph). Do not repeat other subtasks."
    )
    prompt = (
        f"Overall Goal: {task}\n"
        f"Your Subtask ({subtask.get('title', 'Subtask')}): {subtask.get('instructions', '')}"
    )

    if subtask.get("use_tools"):
        output = run_tool_loop(
            prompt,
            TOOLS,
            model=SMALL_MODEL,
            system=system,
            max_steps=4,
            verbose=verbose,
        )
    else:
        output = generate_text(prompt, model=SMALL_MODEL, system=system)

    return {
        "id": str(subtask.get("id", "worker")),
        "title": str(subtask.get("title", "Subtask")),
        "output": output,
    }


def synthesize_results(
    task: str,
    worker_outputs: list[dict[str, str]],
    *,
    stream: bool = True,
) -> str:
    """Synthesize parallel worker results into a live executive brief."""
    sections = "\n\n".join(
        f"### {w['title']} ({w['id']})\n{w['output']}" for w in worker_outputs
    )
    prompt = (
        f"Original Goal: {task}\n\n"
        f"Parallel Worker Results:\n{sections}\n\n"
        "Synthesize these findings into one clear, structured, actionable executive brief."
    )
    if stream:
        return stream_text(prompt, model=MAIN_MODEL)
    return generate_text(prompt, model=MAIN_MODEL)


def run_orchestrator(
    task: str,
    *,
    max_subtasks: int = 4,
    stream: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute Orchestrator -> Parallel Workers -> Streamed Synthesis."""
    if verbose:
        print("  [Running] Orchestrator planning subtasks...")
    plan = plan_subtasks(task, max_subtasks=max_subtasks)
    subtasks = plan["subtasks"]

    if verbose:
        print(f"[Orchestrator] {plan.get('analysis', '')}")
        for st in subtasks:
            print(f"  - {st.get('id')}: {st.get('title')} (tools={bool(st.get('use_tools'))})")
        print(f"  [Running] Executing {len(subtasks)} worker(s) in parallel...")

    worker_outputs: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=max(1, len(subtasks))) as pool:
        future_map = {
            pool.submit(run_worker, task, st, verbose=verbose): st
            for st in subtasks
        }
        for future in as_completed(future_map):
            res = future.result()
            worker_outputs.append(res)
            if verbose:
                print(f"  [Worker Done] {res['id']}: {res['title']}")

    if verbose:
        print("\n=== Live Synthesized Brief ===")
    final_answer = synthesize_results(task, worker_outputs, stream=stream)

    return {
        "task": task,
        "analysis": plan.get("analysis", ""),
        "subtasks": subtasks,
        "worker_outputs": worker_outputs,
        "final_answer": final_answer,
    }


def main() -> None:
    print("=== Real-Time Gemini Orchestrator-Workers ===")
    print(f"Orchestrator/Synth={MAIN_MODEL}, Workers={SMALL_MODEL}.\n")

    picked = prompt_choice_or_custom(
        EXAMPLES,
        "Enter 1 for the example or type your own complex goal: ",
    )
    if picked is None:
        return
    _, task = picked
    print(f"\nGoal: {task}\n")
    run_orchestrator(str(task), stream=True, verbose=True)


if __name__ == "__main__":
    main()
