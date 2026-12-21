"""
Workflow 2: Real-Time Routing (Live Customer & Operations Triage Desk)

Uses Gemini Flash Lite (`SMALL_MODEL`) to classify incoming requests and route
to specialized handlers with live tools and streaming:
  - live_billing_math   -> MAIN_MODEL + calculate, get_current_time
  - live_web_or_docs    -> MAIN_MODEL + fetch_webpage, read_local_file, search_knowledge
  - urgent_escalation   -> MAIN_MODEL + get_current_time
  - general_fast_stream -> SMALL_MODEL (streamed token-by-token live)

Run:
  py routing.py
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from gemini_client import (
    MAIN_MODEL,
    SMALL_MODEL,
    TOOLS,
    chat_json,
    prompt_choice_or_custom,
    run_tool_loop,
    stream_text,
)


@dataclass
class RouteConfig:
    name: str
    description: str
    model: str
    system_prompt: str
    tools: dict[str, Callable[..., Any]]
    stream: bool = False


ROUTES: dict[str, RouteConfig] = {
    "live_billing_math": RouteConfig(
        name="live_billing_math",
        description="Pricing, prorated refunds, discounts, SLA credits, or live time/date math.",
        model=MAIN_MODEL,
        system_prompt=(
            "You are a real-time billing specialist. Always use `calculate` for arithmetic "
            "and `get_current_time` when dates/times are needed. Show a clear breakdown."
        ),
        tools={
            "calculate": TOOLS["calculate"],
            "get_current_time": TOOLS["get_current_time"],
        },
    ),
    "live_web_or_docs": RouteConfig(
        name="live_web_or_docs",
        description="Questions mentioning a URL (http/https), live webpage content, local files, or knowledge base.",
        model=MAIN_MODEL,
        system_prompt=(
            "You are a live research & technical support specialist. Use `fetch_webpage` for URLs, "
            "`read_local_file` for local files, or `search_knowledge` for stored concepts."
        ),
        tools={
            "fetch_webpage": TOOLS["fetch_webpage"],
            "read_local_file": TOOLS["read_local_file"],
            "search_knowledge": TOOLS["search_knowledge"],
        },
    ),
    "urgent_escalation": RouteConfig(
        name="urgent_escalation",
        description="Production outages, security issues, data loss, or urgent escalations.",
        model=MAIN_MODEL,
        system_prompt=(
            "You are an urgent incident triage lead. Output an immediate structured response "
            "with: Severity (P1/P2), Immediate Containment Step, Owner Team, and Customer Reply."
        ),
        tools={"get_current_time": TOOLS["get_current_time"]},
    ),
    "general_fast_stream": RouteConfig(
        name="general_fast_stream",
        description="General questions, quick explanations, or everyday chat needing fast response.",
        model=SMALL_MODEL,
        system_prompt="You are a crisp, helpful real-time assistant. Answer clearly in 2-5 sentences.",
        tools={},
        stream=True,
    ),
}

CLASSIFIER_SCHEMA = {
    "type": "object",
    "properties": {
        "route": {"type": "string", "enum": list(ROUTES.keys())},
        "confidence": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["route", "reason"],
}

EXAMPLES: list[tuple[str, str]] = [
    (
        "[live_billing_math] $480/30-day plan cancelled on day 11 + $15 loyalty credit",
        "A customer paid $480 for a 30-day cycle, cancelled after 11 days, and gets a $15 loyalty credit on top of the prorated refund. What is the total refund?",
    ),
]


def classify_query(query: str) -> dict[str, Any]:
    """Classify a live query using Gemini Flash Lite."""
    route_list = "\n".join(f"- {r.name}: {r.description}" for r in ROUTES.values())
    prompt = (
        "Route the incoming request to the single best category.\n"
        f"Routes:\n{route_list}\n\n"
        f"Request: {query}"
    )
    data = chat_json(prompt, model=SMALL_MODEL, schema=CLASSIFIER_SCHEMA)
    if not isinstance(data, dict):
        return {"route": "general_fast_stream", "confidence": 0.0, "reason": "Fallback"}
    route = data.get("route", "general_fast_stream")
    if route not in ROUTES:
        route = "general_fast_stream"
    return {
        "route": route,
        "confidence": data.get("confidence", 0.0),
        "reason": data.get("reason", ""),
    }


def route_and_handle(query: str, *, verbose: bool = True) -> dict[str, Any]:
    """Classify and execute the matched real-time Gemini route."""
    if verbose:
        print("  [Running] Classifying request with Gemini Flash Lite...")
    info = classify_query(query)
    cfg = ROUTES[info["route"]]

    if verbose:
        print(f"  [Router] -> {cfg.name} ({cfg.model}) | Reason: {info['reason']}")

    if cfg.stream and not cfg.tools:
        if verbose:
            print("  [Streaming Response] ", end="", flush=True)
        answer = stream_text(query, model=cfg.model, system=cfg.system_prompt)
    elif cfg.tools:
        answer = run_tool_loop(
            query,
            cfg.tools,
            model=cfg.model,
            system=cfg.system_prompt,
            max_steps=5,
            verbose=verbose,
        )
        if verbose:
            print(f"\n[Response]\n{answer}")
    else:
        answer = stream_text(query, model=cfg.model, system=cfg.system_prompt)

    return {
        "query": query,
        "route": cfg.name,
        "model": cfg.model,
        "reason": info["reason"],
        "response": answer,
    }


def main() -> None:
    print("=== Real-Time Gemini Routing Desk ===")
    print(f"Router={SMALL_MODEL}, Specialists={MAIN_MODEL}.\n")

    picked = prompt_choice_or_custom(
        EXAMPLES,
        "Enter 1 for the example or type your own request/URL: ",
    )
    if picked is None:
        return
    _, query = picked
    print(f"\nIncoming: {query}")
    route_and_handle(str(query), verbose=True)


if __name__ == "__main__":
    main()
