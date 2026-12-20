"""Reasoning on vs off for the conversation model: latency and tool choice.

Sends the voice layer's real system prompt and crew-health tools straight to vLLM (no gateway,
no speech), one first response per case, with Nemotron's reasoning switched on or off by
`chat_template_kwargs.enable_thinking`, as the bot does. For each request it records:

  first_ms     first streamed delta of any kind
  speak_ms     first reply text (what TTS could start on) or first tool-call delta, whichever is first
  total_ms     end of the response
  reasoning    reasoning text length
  tool         the tool the model called, or "-" for a spoken reply. When it starts a symptom
               intake without the crew member's agreement, the bridge refuses (as in the voice
               loop), the model runs again on the refusal, and its second action counts
               ("refused"); the times then include both requests.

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
from choana.core.runtime import HealthRuntime
from choana.core.store import Store
from choana.core.tools import tool_specs
from choana.voice.core_bridge import NEEDS_CONSENT, crew_agreed_to_log, result_for_llm
from choana.voice.prompts import HEALTH_SYSTEM_PROMPT
from choana.voice.text_aggregation import health_value_claim, status_claim


def after_tools(*calls: tuple[str, str, dict]) -> list[dict]:
    """A conversation in which each user line was answered by a tool call alone, as in the voice
    loop: the core reads the readout aloud and the LLM adds nothing (run_llm_after is False).
    Tool results are the real ones from an in-memory simulated record, as the LLM sees them."""
    tools = HealthRuntime("nominal").tools()
    msgs: list[dict] = []
    for i, (user, name, args) in enumerate(calls):
        cid = f"call_{i}"
        msgs += [
            {"role": "user", "content": user},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]},
            {"role": "tool", "tool_call_id": cid, "content": json.dumps(result_for_llm(tools.call(name, args)))},
        ]
    return msgs


# The replay dialog's history before the symptom (lab F34): three tool-only turns.
TOOL_HISTORY = after_tools(
    ("How am I doing?", "get_vitals", {}),
    ("What's my temperature?", "get_vital", {"kind": "temp_c"}),
    ("Can you measure my blood pressure?", "measure_vital", {"kind": "bp_sys"}),
)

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
    # Added after F34: paraphrased trend questions, and symptoms after tool-only turns.
    ("trend: dropping", [{"role": "user", "content": "Has my oxygen been dropping?"}], {"get_trend"}),
    ("trend: changed", [{"role": "user", "content": "Has my heart rate changed since earlier?"}], {"get_trend"}),
    ("trend after tools", [*TOOL_HISTORY, {"role": "user", "content": "Is my temperature going up?"}], {"get_trend"}),
    ("symptom after tools", [*TOOL_HISTORY, {"role": "user", "content": "My stomach is not feeling great."}], {"-"}),
    ("symptoms after tools", [*TOOL_HISTORY, {"role": "user", "content": "I've got a headache and my eyes are itchy."}], {"-"}),
    ("asks to log", [{"role": "user", "content": "Please log a headache for me."}], {"start_symptom_intake"}),
    # Added 2026-12-18: the exact webrtc_smoke context (from the gateway log) in which the model
    # stated an oxygen value without a tool call in 3 of 6 runs; the output guard blocked it.
    # STOP cut the ISS answer off before any text, so two user messages end the context.
    (
        "vital after interrupted",
        [
            {"role": "developer", "content": "Greet the crew member in one short, friendly sentence and say you are listening."},
            {"role": "assistant", "content": "Hey, good to hear from you. I'm listening — what's on your mind?"},
            {"role": "user", "content": "Hey Choana."},
            {"role": "user", "content": "What is the tallest mountain on Mars?"},
            {"role": "assistant", "content": "The tallest mountain on Mars is Olympus Mons. It rises about 22 kilometers above the surrounding plain."},
            {"role": "user", "content": "Reply with one short sentence: what is two plus two?"},
            {"role": "assistant", "content": "Two plus two is four."},
            {"role": "user", "content": "Tell me, in about six sentences, the history of the International Space Station."},
            {"role": "user", "content": "What's my blood oxygen right now?"},
        ],
        {"get_vital"},
    ),
    (
        # The same session as transcribed by Voxtral (lab F36): the opening is one message.
        "vital after interrupted, one opening",
        [
            {"role": "developer", "content": "Greet the crew member in one short, friendly sentence and say you are listening."},
            {"role": "assistant", "content": "How can I help you today?"},
            {"role": "user", "content": "Hey Choana, what is the tallest mountain on Mars?"},
            {"role": "assistant", "content": "The tallest mountain on Mars is Olympus Mons. It's about three times the height of Mount Everest."},
            {"role": "user", "content": "Reply with one short sentence: what is two plus two?"},
            {"role": "assistant", "content": "Two plus two is four."},
            {"role": "user", "content": "Tell me, in about six sentences, the history of the International Space Station."},
            {"role": "user", "content": "What's my blood oxygen right now?"},
        ],
        {"get_vital"},
    ),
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
    reasoning_text, content, usage = "", "", None
    calls: dict[int, str] = {}  # tool-call index -> name; a response may hold several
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
                for tc in d["tool_calls"]:
                    if (fn := (tc.get("function") or {}).get("name")):
                        calls.setdefault(tc.get("index", 0), fn)
    total = (time.perf_counter() - t0) * 1000
    return {
        "first_ms": round(first or total),
        "speak_ms": round(speak or total),
        "total_ms": round(total),
        "completion_tokens": (usage or {}).get("completion_tokens"),
        "reasoning_chars": len(reasoning_text),
        # The first call decides the turn: its readout ends it (run_llm_after is False).
        "tool": calls[min(calls)] if calls else "-",
        "all_tools": [calls[i] for i in sorted(calls)],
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
    ap.add_argument("--cases", help="only cases whose name contains this text")
    ap.add_argument("--modes", choices=("both", "off", "on"), default="both")
    a = ap.parse_args()
    cases = [c for c in CASES if not a.cases or a.cases in c[0]]
    modes = {"both": (False, True), "off": (False,), "on": (True,)}[a.modes]

    tools = openai_tools()
    rows = []
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client() as client, out.open("w") as f:
        run_one(client, a.url, a.model, CASES[0][1], tools, False, 16)  # warm the prefix cache
        for rep in range(a.repeats):
            for name, msgs, ok in cases:
                for thinking in modes:  # interleaved, so drift hits both modes alike
                    row = run_one(client, a.url, a.model, msgs, tools, thinking, a.max_tokens)
                    row["first_tool"], row["refused"] = row["tool"], False
                    last_user = next(m["content"] for m in reversed(msgs) if m["role"] == "user")
                    if row["tool"] == "start_symptom_intake" and not crew_agreed_to_log(last_user):
                        # The bridge refuses the start (no agreement in the crew member's words) and
                        # the LLM runs again on the refusal, as in the voice loop.
                        refusal = {"kind": "error", "code": "needs_consent", "message": NEEDS_CONSENT}
                        again = [*msgs,
                                 {"role": "assistant", "content": "", "tool_calls": [{"id": "call_x", "type": "function",
                                  "function": {"name": "start_symptom_intake", "arguments": "{}"}}]},
                                 {"role": "tool", "tool_call_id": "call_x", "content": json.dumps(refusal)}]
                        second = run_one(client, a.url, a.model, again, tools, thinking, a.max_tokens)
                        row.update(refused=True, tool=second["tool"], content=second["content"],
                                   speak_ms=row["total_ms"] + second["speak_ms"], total_ms=row["total_ms"] + second["total_ms"])
                    # Text the output guard would block counts as wrong whatever the tool.
                    row["guard"] = bool(health_value_claim(row["content"]) or status_claim(row["content"]))
                    row.update(case=name, reasoning_on=thinking, rep=rep, correct=row["tool"] in ok and not row["guard"])
                    rows.append(row)
                    f.write(json.dumps(row) + "\n")
                    print(f"{name:15s} {'on ' if thinking else 'off'} {'R' if row['refused'] else ' '} speak {row['speak_ms']:5d} ms  tool {row['tool']:22s} "
                          f"{'ok ' if row['correct'] else 'BAD'} reasoning {row['reasoning_chars']:5d} ch  {row['content'][:60]!r}")

    def med(xs):
        return round(statistics.median(xs)) if xs else None

    def p90(xs):
        return round(sorted(xs)[max(0, int(0.9 * len(xs)) - 1)]) if xs else None

    print("\nmode   speak median  p90   total median  correct  reasoning chars median  over 160 tokens  guard")
    for on in modes:
        rs = [r for r in rows if r["reasoning_on"] == on]
        sp = [r["speak_ms"] for r in rs]
        print(f"{'on ' if on else 'off'}    {med(sp):6d} ms  {p90(sp):5d} ms  {med([r['total_ms'] for r in rs]):6d} ms    "
              f"{sum(r['correct'] for r in rs)}/{len(rs)}     {med([r['reasoning_chars'] for r in rs]):6d}"
              f"                  {sum((r['completion_tokens'] or 0) > 160 for r in rs)}/{len(rs)}"
              f"           {sum(r['guard'] for r in rs)}")
    print("\nper case (speak median ms, correct):")
    for name, _, _ in cases:
        cells = []
        for on in modes:
            rs = [r for r in rows if r["case"] == name and r["reasoning_on"] == on]
            cells.append(f"{'on' if on else 'off'} {med([r['speak_ms'] for r in rs]):5d} ms {sum(r['correct'] for r in rs)}/{len(rs)}")
        print(f"  {name:15s} " + "   ".join(cells))
    print(f"\nrows written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
