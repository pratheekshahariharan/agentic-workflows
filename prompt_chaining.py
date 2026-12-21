"""
Workflow 1: Real-Time Prompt Chaining (Gemini API + Programmatic Gates + Streaming)

Pipeline:
  Topic -> [Step 1: 3-Bullet Outline] -> [Gate 1: Check >= 3 bullets]
        -> [Step 2: Short Draft]      -> [Gate 2: Check >= 40 words]
        -> [Step 3: Stream Translate / Transform] -> Final Output

Run:
  py prompt_chaining.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from gemini_client import (
    MAIN_MODEL,
    SMALL_MODEL,
    generate_text,
    prompt_choice_or_custom,
    prompt_user,
    stream_text,
)


@dataclass
class ChainStep:
    name: str
    prompt_template: str
    model: str = MAIN_MODEL
    system: str | None = None
    gate: Callable[[str], tuple[bool, str]] | None = None
    stream: bool = False


@dataclass
class ChainResult:
    passed: bool
    final_output: str
    steps: list[dict[str, str]] = field(default_factory=list)
    failed_step: str | None = None
    failure_reason: str | None = None


def validate_outline(text: str) -> tuple[bool, str]:
    """Gate 1: Verify at least 3 bullet or numbered items exist."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    items = [ln for ln in lines if ln.startswith(("-", "*", "•")) or ln[:2].rstrip(".").isdigit()]
    if len(items) < 3:
        return False, f"Expected >= 3 bullet points, got {len(items)}."
    return True, f"Outline valid ({len(items)} items)."


def validate_draft_length(text: str, min_words: int = 40) -> tuple[bool, str]:
    """Gate 2: Verify the draft meets the minimum word count."""
    words = len(text.split())
    if words < min_words:
        return False, f"Draft too short ({words} words < {min_words})."
    return True, f"Draft valid ({words} words)."


def run_chain(
    initial_input: str,
    steps: list[ChainStep],
    *,
    max_retries_per_gate: int = 1,
) -> ChainResult:
    """Execute a gated Gemini prompt chain, streaming the final step live."""
    current_text = initial_input
    history: list[dict[str, str]] = []

    for step in steps:
        prompt = (
            step.prompt_template
            .replace("{input}", current_text)
            .replace("{original}", initial_input)
        )
        output = ""
        gate_ok = True
        gate_msg = "No gate"
        print(f"\n[Running] {step.name} ({step.model})...")

        for attempt in range(max_retries_per_gate + 1):
            attempt_prompt = prompt if attempt == 0 else (
                f"{prompt}\n\nPrevious attempt failed check ({gate_msg}). Fix that issue."
            )
            if step.stream and step.gate is None:
                output = stream_text(attempt_prompt, model=step.model, system=step.system)
            else:
                output = generate_text(attempt_prompt, model=step.model, system=step.system)

            if step.gate is None:
                gate_ok, gate_msg = True, "No gate"
                break

            gate_ok, gate_msg = step.gate(output)
            if gate_ok:
                break

        history.append({
            "step": step.name,
            "model": step.model,
            "output": output,
            "gate": gate_msg,
        })
        print(f"[Gate] {gate_msg}")
        if not step.stream:
            print(output)

        if not gate_ok:
            return ChainResult(
                passed=False,
                final_output=output,
                steps=history,
                failed_step=step.name,
                failure_reason=gate_msg,
            )
        current_text = output

    return ChainResult(passed=True, final_output=current_text, steps=history)


def build_simple_chain(final_instruction: str = "Translate into Spanish") -> list[ChainStep]:
    """Create a simple 3-step outline -> draft -> transform chain."""
    return [
        ChainStep(
            name="1_outline",
            model=SMALL_MODEL,
            system="You write clear, concise outlines.",
            prompt_template="Create a 3-bullet outline ('-' bullets) for:\n{input}",
            gate=validate_outline,
        ),
        ChainStep(
            name="2_draft",
            model=MAIN_MODEL,
            system="You write clear, engaging short copy.",
            prompt_template="Write a short 60-90 word paragraph expanding this outline:\n{input}",
            gate=lambda t: validate_draft_length(t, min_words=40),
        ),
        ChainStep(
            name="3_transform",
            model=SMALL_MODEL,
            system="Follow the transformation instruction cleanly.",
            prompt_template=f"{final_instruction}:\n{{input}}",
            stream=True,
        ),
    ]


EXAMPLES: list[tuple[str, dict[str, str]]] = [
    (
        "Product Launch Post -> Spanish Translation (Smart Water Bottle)",
        {
            "topic": "A smart water bottle that glows gently to remind you to drink water every hour.",
            "step3": "Translate the paragraph into Spanish",
        },
    ),
]


def main() -> None:
    print("=== Real-Time Gemini Prompt Chaining ===")
    print(f"Models: small={SMALL_MODEL}, main={MAIN_MODEL}.\n")

    picked = prompt_choice_or_custom(
        EXAMPLES,
        "Enter 1 for the example or type your own topic: ",
    )
    if picked is None:
        return

    is_example, payload = picked
    if is_example:
        topic = payload["topic"]
        step3 = payload["step3"]
    else:
        topic = str(payload)
        step3 = prompt_user(
            "Step 3 instruction (e.g., 'Translate to Spanish', 'Summarize in 2 bullets'): "
        )
        if step3 is None:
            return

    result = run_chain(topic, build_simple_chain(step3))
    if not result.passed:
        print(f"\n[Halted] Failed at '{result.failed_step}': {result.failure_reason}")


if __name__ == "__main__":
    main()
