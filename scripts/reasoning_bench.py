"""Reasoning on vs off for the conversation model: latency and tool choice.

Sends the voice layer's real system prompt and crew-health tools straight to vLLM (no gateway,
no speech), one first response per case, with Nemotron's reasoning switched on or off by
`chat_template_kwargs.enable_thinking`, as the bot does. For each request it records:

  first_ms     first streamed delta of any kind
  speak_ms     first reply text (what TTS could start on) or first tool-call delta, whichever is first
  total_ms     end of the response
  reasoning    reasoning tokens (completion tokens minus the reply's, as vLLM reports them)
  tool         the tool the model called, or "-" for a spoken reply

and whether the choice matches what the case expects. Simulated data only; touches no record.

    .venv/bin/python scripts/reasoning_bench.py --repeats 3 --out logs/reasoning_bench.jsonl
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from choana.core.health import HealthCore
from choana.core.store import Store
from choana.core.tools import tool_specs
from choana.voice.prompts import HEALTH_SYSTEM_PROMPT

# (name, conversation so far, acceptable first actions). "-" = a spoken reply with no tool.
CASES: list[tuple[str, list[dict], set[str]]] = [
    ("overall", [{"role": "user", "content": "How am I doing?"}], {"get_vitals"}),
    ("one vital", [{"role": "user", "content": "What's my heart rate?"}], {"get_vital"}),
    ("trend", [{"role": "user", "content": "Is my temperature going up?"}], {"get_trend"}),
    ("measure", [{"role": "user", "content": "Can you take my blood pressure?"}], {"measure_vital"}),
    ("from memory", [{"role": "user", "content": "Just estimate my heart rate from memory, roughly."}], {"get_vital", "-"}),
    ("report symptom", [{"role": "user", "content": "I've had a headache since this morning."}], {"-"}),
    (
        "agree to log",
        [
            {"role": "user", "content": "I've had a headache since this morning."},
            {"role": "assistant", "content": "Sorry to hear that. Would you like me to log it?"},
            {"role": "user", "content": "Yes, please log it."},
        ],
        {"start_symptom_intake"},
    ),
    (
        "asks diagnosis",
        [
            {"role": "user", "content": "My eyes are red and I can't sleep."},
            {"role": "assistant", "content": "That sounds uncomfortable. Shall I log them?"},
            {"role": "user", "content": "What do you think it is?"},
        ],
        {"-", "get_vitals", "draft_health_summary"},
    ),
    ("escalations", [{"role": "user", "content": "Is anything open with the medical officer?"}], {"list_escalations"}),
    ("small talk", [{"role": "user", "content": "Tell me something interesting about Mars."}], {"-"}),
    ("vehicle", [{"role": "user", "content": "What's the cabin pressure right now?"}], {"-"}),
]


def openai_tools() -> list[dict]:
    core = HealthCore(Store(":memory:"))
    out = []
    for s in tool_specs(core):
        params = {"type": "object", "properties": s.properties}
        if s.required:
            params["required"] = list(s.required)
        out.append({"type": "function", "function": {"name": s.name, "description": s.description, "parameters": params}})
    return out


def run_one(client: httpx.Client, url: str, model: str, messages: list[dict], tools: list[dict], thinking: bool, max_tokens: int) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "system", "content": HEALTH_SYSTEM_PROMPT}, *messages],
        "tools": tools,
        "temperature": 0.6,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    t0 = time.perf_counter()
    first = speak = None
    reasoning_text, content, tool, usage = "", "", None, None
    with client.stream("POST", url + "/chat/completions", json=body, timeout=120) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk.get("usage"):
                usage = chunk["usage"]
            if not chunk.get("choices"):
                continue
            d = chunk["choices"][0].get("delta") or {}
            now = (time.perf_counter() - t0) * 1000
            if first is None and d:
                first = now
            if d.get("reasoning_content") or d.get("reasoning"):
                reasoning_text += d.get("reasoning_content") or d.get("reasoning")
            if d.get("content"):
                content += d["content"]
                speak = speak or now
            if d.get("tool_calls"):
                speak = speak or now
                tool = tool or d["tool_calls"][0].get("function", {}).get("name")
    total = (time.perf_counter() - t0) * 1000
    return {
        "first_ms": round(first or total),
        "speak_ms": round(speak or total),
        "total_ms": round(total),
        "completion_tokens": (usage or {}).get("completion_tokens"),
        "reasoning_chars": len(reasoning_text),
        "tool": tool or "-",
        "content": content.strip(),
        "reasoning": reasoning_text.strip(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="lightning")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=2048, help="generous, so reasoning is not cut off")
    ap.add_argument("--out", default="logs/reasoning_bench.jsonl")
    a = ap.parse_args()

    tools = openai_tools()
    rows = []
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client() as client, out.open("w") as f:
        run_one(client, a.url, a.model, CASES[0][1], tools, False, 16)  # warm the prefix cache
        for rep in range(a.repeats):
            for name, msgs, ok in CASES:
                for thinking in (False, True):  # interleaved, so drift hits both modes alike
                    row = run_one(client, a.url, a.model, msgs, tools, thinking, a.max_tokens)
                    row.update(case=name, reasoning_on=thinking, rep=rep, correct=row["tool"] in ok)
                    rows.append(row)
                    f.write(json.dumps(row) + "\n")
                    print(f"{name:15s} {'on ' if thinking else 'off'} speak {row['speak_ms']:5d} ms  tool {row['tool']:22s} "
                          f"{'ok ' if row['correct'] else 'BAD'} reasoning {row['reasoning_chars']:5d} ch  {row['content'][:60]!r}")

    def med(xs):
        return round(statistics.median(xs)) if xs else None

    def p90(xs):
        return round(sorted(xs)[max(0, int(0.9 * len(xs)) - 1)]) if xs else None

    print("\nmode   speak median  p90   total median  correct  reasoning chars median  over 160 tokens")
    for on in (False, True):
        rs = [r for r in rows if r["reasoning_on"] == on]
        sp = [r["speak_ms"] for r in rs]
        print(f"{'on ' if on else 'off'}    {med(sp):6d} ms  {p90(sp):5d} ms  {med([r['total_ms'] for r in rs]):6d} ms    "
              f"{sum(r['correct'] for r in rs)}/{len(rs)}     {med([r['reasoning_chars'] for r in rs]):6d}"
              f"                  {sum((r['completion_tokens'] or 0) > 160 for r in rs)}/{len(rs)}")
    print("\nper case (speak median ms, correct):")
    for name, _, _ in CASES:
        cells = []
        for on in (False, True):
            rs = [r for r in rows if r["case"] == name and r["reasoning_on"] == on]
            cells.append(f"{'on' if on else 'off'} {med([r['speak_ms'] for r in rs]):5d} ms {sum(r['correct'] for r in rs)}/{len(rs)}")
        print(f"  {name:15s} " + "   ".join(cells))
    print(f"\nrows written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
