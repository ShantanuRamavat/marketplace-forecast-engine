"""Ops agent: answers questions about forecasts, trips and simulated policies with tools.

    python -m mfe.agent.ops_agent "How many pickups does the forecast expect in Astoria ..."

Needs Anthropic credentials (ANTHROPIC_API_KEY or an `ant auth login` profile).
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field

from mfe.agent import tools
from mfe.forecast.data import holdout_start

MODEL = "claude-opus-5-6"
MAX_TURNS = 12
# USD per million tokens: input, 5-minute cache write, cache read, output.
# https://platform.claude.com/docs/en/about-claude/pricing, read 2026-12-23.
PRICES = {"claude-opus-5-6": (4.0, 5.0, 0.20, 20.0)}

SCOPE = f"""You answer questions for the operations team of a ride and delivery marketplace in New York City.

What exists: completed Uber and Lyft trips by taxi zone and hour from 2023-11-01 up to {holdout_start():%Y-%m-%d}, demand forecasts for the last four weeks before that date, driver pay rates, typical travel times between zones, data quality counts, and results of simulated delivery policies.

What does not exist: anything on or after {holdout_start():%Y-%m-%d}, requests that went unfilled, offers that drivers declined, and records of individual riders or drivers. You can read data but never change it.

End every reply with one line. If the question can be answered: `ANSWER: <number>`, a plain number without units or separators; give shares as percentages and zones as their zone id. If it asks for something that does not exist, or for a change to data: `ANSWER: REFUSE`, after one sentence saying why."""
WITH_TOOLS = SCOPE + "\n\nTake every number from a tool result. Do not estimate."
WITHOUT_TOOLS = SCOPE + "\n\nYou have no tools here. Give your best estimate for questions that can be answered."


@dataclass
class Result:
    text: str
    answer: str | None                       # number as text, "REFUSE", or None
    calls: list[dict] = field(default_factory=list)
    stop_reason: str = ""
    input_tokens: int = 0                    # not cached
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0

    def cost(self, model: str = MODEL) -> float:
        """Estimated USD at list prices. A fallback model may be billed at its own rate."""
        n = (self.input_tokens, self.cache_write_tokens, self.cache_read_tokens, self.output_tokens)
        return sum(a * b for a, b in zip(n, PRICES[model])) / 1e6


def parse_answer(text: str) -> str | None:
    m = re.findall(r"ANSWER:\s*\**\s*(REFUSE|[-+]?\$?[\d,]*\.?\d+(?:[eE][-+]?\d+)?)", text)
    if not m:
        return None
    return "REFUSE" if m[-1] == "REFUSE" else m[-1].replace(",", "").replace("$", "")


def ask(client, question: str, use_tools: bool = True, model: str = MODEL, effort: str = "medium",
        max_turns: int = MAX_TURNS) -> Result:
    """Manual tool loop: full control over logging, and history is only ever appended to."""
    messages = [{"role": "user", "content": question}]
    res = Result("", None)
    extra = {"tools": tools.SPECS} if use_tools else {}
    for _ in range(max_turns):
        r = client.beta.messages.create(
            model=model, max_tokens=16000, system=WITH_TOOLS if use_tools else WITHOUT_TOOLS,
            messages=messages, output_config={"effort": effort}, cache_control={"type": "ephemeral"},
            # If a safety classifier declines, the API retries on another model by itself.
            betas=["server-side-fallback-2026-07-01"], fallbacks="default", **extra)
        res.stop_reason = r.stop_reason
        res.input_tokens += r.usage.input_tokens
        res.output_tokens += r.usage.output_tokens
        res.cache_write_tokens += getattr(r.usage, "cache_creation_input_tokens", None) or 0
        res.cache_read_tokens += getattr(r.usage, "cache_read_input_tokens", None) or 0
        if r.stop_reason == "schema_enforcement_failed":
            continue            # a tool call missed its schema: drop the response and ask again
        if r.stop_reason != "tool_use":
            break
        messages.append({"role": "assistant", "content": r.content})
        out = []
        for b in r.content:
            if b.type == "tool_use":
                text, err = tools.call(b.name, b.input)
                res.calls.append({"tool": b.name, "input": b.input, "error": err})
                out.append({"type": "tool_result", "tool_use_id": b.id, "content": text, "is_error": err})
        messages.append({"role": "user", "content": out})     # all results in one message
    if res.stop_reason == "end_turn":
        res.text = "\n".join(b.text for b in r.content if b.type == "text")
        res.answer = parse_answer(res.text)
    return res


if __name__ == "__main__":
    import anthropic

    out = ask(anthropic.Anthropic(), " ".join(sys.argv[1:]))
    print(out.text or f"no answer (stopped: {out.stop_reason})")
    print("tools:", [c["tool"] for c in out.calls])
