"""Bridge from the conversation layer (L1) to the mission core (L0): Milestone 2.

The LLM gets the core's tools (choana.core.tools, the same surface the MCP server exposes).
When a tool returns verified readouts, the bridge:

  1. sends each readout to the client as a `choana-readout` message (VERIFIED in the UI),
  2. marks it for the readout earcon and speaks its text VERBATIM through TTS
     (a TTSSpeakFrame, which never passes through the LLM or the output guard),
  3. returns to the LLM only that the readout was already spoken, and, for a readout
     that answers the question, does not run the LLM again, so it cannot restate the values.

The crew member's own words, not the LLM's (found in the first scripted dialog, lab F19: the
LLM answered a whole intake by itself in one turn, inventing the onset and a severity of 5):
  * one intake answer per user turn: an answer is accepted only if the crew member has spoken
    since the previous intake step (starting the intake does not use up the turn);
  * a severity must appear, as digits or a number word, in the crew member's last message;
  * a yes/no to the read-back must match the crew member's last message.
The last message is read from the LLM context, so it covers speech (ASR) and typed text.

Pure decision logic is in module-level functions, so it is tested without a pipeline
(tests/test_core_bridge.py).
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable

from loguru import logger

from choana.core.intake import NO, YES
from choana.core.tools import HealthTools, readouts_of

ALREADY_SPOKEN = (
    "These readouts were already read aloud to the crew member, verbatim, by the mission core. "
    "Do not repeat, round, or rephrase their values."
)

_AFFIRM = re.compile(r"\b(yes|yeah|yep|yup|correct|right|confirm(?:ed)?|affirmative|that's right|sure)\b", re.IGNORECASE)
_NEGATE = re.compile(r"\b(no|nope|not|wrong|incorrect|negative|don't|cancel)\b", re.IGNORECASE)


_NUMBER_WORDS = {
    w: i for i, w in enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"])
}


# ---- pure decision logic ------------------------------------------------------------------


def numbers_said(text: str | None) -> set[int]:
    """Whole numbers 0-10 the person said, as digits or words."""
    t = (text or "").lower()
    found = {int(n) for n in re.findall(r"\b\d{1,2}\b", t)}
    found |= {v for w, v in _NUMBER_WORDS.items() if re.search(rf"\b{w}\b", t)}
    return {n for n in found if 0 <= n <= 10}


def user_messages(messages: list) -> list[str]:
    """Text of the user messages in an LLM context, oldest first."""
    out = []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, list):
            c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
        out.append(str(c or ""))
    return out


def check_intake_answer(step: str | None, answer: str, user_turns: int, last_step_turn: int, user_text: str | None) -> str | None:
    """Why an intake answer passed by the LLM must be refused, or None if it may go to the core."""
    if step is None:
        return None  # no intake: the core will refuse
    if user_turns <= last_step_turn:
        return "Ask the crew member this question and wait for their answer: one answer per turn."
    if step == "severity":
        try:
            n = int(str(answer).strip())
        except ValueError:
            return None  # the core rejects it
        if n not in numbers_said(user_text):
            return f"The crew member did not say {n}. Ask them for the severity, from 0 to 10."
    if step == "confirm" and not crew_words_support(answer, user_text):
        return "The crew member must say yes or no to the read-back themselves. Ask them."
    return None


def crew_words_support(answer: str, user_text: str | None) -> bool:
    """Whether the crew member's own last words support a yes/no answer at the read-back."""
    a = answer.strip().lower()
    words = user_text or ""
    if a in YES:
        return bool(_AFFIRM.search(words)) and not _NEGATE.search(words)
    if a in NO:
        return bool(_NEGATE.search(words))
    return True  # not a yes/no: validated by the core itself


def run_llm_after(result: dict) -> bool:
    """Whether the LLM should speak after a tool result.

    Readouts that answer the question end the turn: the LLM has nothing to add and must not
    restate values. A hint with a question to ask (and no read-back) lets the LLM ask it in its
    own words. Errors let the LLM explain briefly.
    """
    kind = result.get("kind")
    if kind == "error":
        return True
    if kind == "hint":
        if result.get("done") or result.get("step") == "confirm":
            return False  # the read-back or the logged readout already says it all
        return bool(result.get("prompt"))
    return False  # verified_utterance or readouts


def result_for_llm(result: dict) -> dict:
    """What the LLM sees: everything except readout text it might be tempted to repeat."""
    spoken = [{"provenance_id": r["provenance_id"], "template_id": r["template_id"]} for r in readouts_of(result)]
    out: dict = {"kind": result.get("kind")}
    if spoken:
        out["spoken_to_user"] = spoken
        out["note"] = ALREADY_SPOKEN
    for k in ("step", "prompt", "options", "done", "code", "message"):
        if k in result:
            out[k] = result[k]
    return out


# ---- pipeline glue ------------------------------------------------------------------------


class CoreBridge:
    def __init__(
        self,
        tools: HealthTools,
        speak: Callable[[str], Awaitable[None]],
        send_to_client: Callable[[dict], Awaitable[None]],
        session_id: str = "",
    ):
        self.tools = tools
        self.speak = speak  # speaks text verbatim, as a verified readout
        self.send_to_client = send_to_client
        self.session_id = session_id
        self.last_user_text: str | None = None
        self.user_turns = 0  # user messages seen in the context
        self._intake_turn = -1  # user turn of the last accepted intake step
        # Acknowledged escalations are history; open ones are announced when the session starts.
        self._seen_escalations: set[int] = {
            e.id for e in tools.core.store.escalations(tools.operator) if e.status != "raised"
        }

    def function_schemas(self):
        from pipecat.adapters.llm.schemas.function_schema import FunctionSchema

        return [
            FunctionSchema(name=s.name, description=s.description, properties=s.properties, required=list(s.required))
            for s in self.tools.specs.values()
        ]

    def register(self, llm) -> None:
        for name in self.tools.specs:
            llm.register_function(name, self._handler)

    def note_user_text(self, text: str | None) -> None:
        self.last_user_text = text

    def note_context(self, messages: list) -> None:
        users = user_messages(messages)
        self.user_turns = len(users)
        self.last_user_text = users[-1] if users else None

    async def deliver(self, readouts: list[dict]) -> None:
        for ro in readouts:
            await self.send_to_client({"type": "choana-readout", **{k: ro[k] for k in ("provenance_id", "template_id", "text", "values", "profile_ref", "ts")}})
            await self.speak(ro["text"])

    async def call(self, name: str, args: dict) -> dict:
        """Run one tool call for the LLM; speak any readouts; return the raw result."""
        core, op = self.tools.core, self.tools.operator
        if name == "answer_symptom_intake":
            status = core.intake_status(op)
            step = status["step"] if status["active"] else None
            answer = str(args.get("answer", ""))
            reason = check_intake_answer(step, answer, self.user_turns, self._intake_turn, self.last_user_text)
            if reason:
                logger.warning(f"[{self.session_id}] intake {step}={answer!r} refused: {reason} (crew said {self.last_user_text!r})")
                core.store.audit(core.clock.now(), "llm", "intake_rejected", step=step, answer=answer, reason=reason)
                return {"kind": "error", "code": "needs_crew_words", "message": reason}
        result = self.tools.call(name, args)
        if result.get("kind") == "hint":
            if name == "start_symptom_intake":
                self._intake_turn = self.user_turns - 1  # the request itself may carry the first answer
            elif name == "answer_symptom_intake":
                self._intake_turn = self.user_turns
        logger.info(f"[{self.session_id}] tool {name}({args}) -> {result.get('kind')} {result.get('code', '')}")
        await self.deliver(readouts_of(result))
        self._seen_escalations |= {e.id for e in core.store.escalations(op)}
        return result

    async def _handler(self, params) -> None:
        from pipecat.frames.frames import FunctionCallResultProperties

        if params.context is not None:
            self.note_context(params.context.get_messages())
        result = await self.call(params.function_name, dict(params.arguments or {}))
        await params.result_callback(
            result_for_llm(result), properties=FunctionCallResultProperties(run_llm=run_llm_after(result))
        )

    async def watch_escalations(self, interval: float = 2.0) -> None:
        """Announce open escalations: those already raised when the session starts, then any
        raised while it is open (e.g. a critical vital)."""
        try:
            await self._watch(interval)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - a silent watcher would hide escalations; log it
            logger.exception(f"[{self.session_id}] escalation watcher failed")

    async def _watch(self, interval: float) -> None:
        core, op = self.tools.core, self.tools.operator
        first = True
        while True:
            await asyncio.sleep(3.0 if first else interval)  # let the greeting start first
            first = False
            self.tools.sync()
            with self.tools.lock:
                new = [e for e in core.store.escalations(op, "raised") if e.id not in self._seen_escalations]
                readouts = [core.escalation_readout(e.id, "core").to_dict() for e in new]
            for e in new:
                self._seen_escalations.add(e.id)
            if readouts:
                logger.info(f"[{self.session_id}] announcing {len(readouts)} new escalation(s)")
                await self.deliver(readouts)
