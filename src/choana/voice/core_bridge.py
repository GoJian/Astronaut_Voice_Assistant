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
  * answers cannot outpace the crew member: no more accepted intake answers than user turns
    since the intake began, counting the turn that started it (a late answer plus the next
    one in the same message is fine; five in one turn is not);
  * a severity must appear, as digits or a number word, in the crew member's last message;
  * a yes/no to the read-back must match the crew member's last message.
The last message is read from the LLM context, so it covers speech (ASR) and typed text.

The intake's questions are the core's: each step's question (with its options) is spoken
verbatim by the bridge, and a refused answer is answered by re-asking that question. The LLM
only maps the crew member's reply to the step the core is on (lab F26: when the LLM wrote the
questions it lost track of the step, asked for a severity while the core waited for the onset,
and invented scales).

Red flags from the crew member's own words: every user message (speech or typed) is screened
by the core (HealthCore.screen_words) before the LLM sees it, and an escalation is spoken at
once, whether or not the LLM starts an intake (lab F24: it did not, for "I have some chest
pain, please log it").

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


def check_intake_answer(
    step: str | None, answer: str, user_turns: int, start_turn: int, answers_accepted: int, user_text: str | None
) -> str | None:
    """Why an intake answer passed by the LLM must be refused, or None if it may go to the core.

    `start_turn` is the user turn in which the intake started; answers may not outnumber the
    user turns from that one on."""
    if step is None:
        return None  # no intake: the core will refuse
    if answers_accepted >= user_turns - start_turn + 1:
        return "Wait for the crew member's answer to this step; do not answer it for them."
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


def spoken_question(step: str, prompt: str, options: list[str]) -> str:
    """The core's question for an intake step, as it is spoken (verbatim, by the bridge)."""
    if step == "onset" and options:
        return f"{prompt.rstrip('?')}: {', '.join(options[:-1])}, or {options[-1]}?"
    return prompt


def intake_question(result: dict) -> str | None:
    """The question to speak after an intake result, or None."""
    if result.get("kind") == "hint" and not result.get("done") and result.get("step") != "confirm" and result.get("prompt"):
        return spoken_question(result["step"], result["prompt"], result.get("options") or [])
    if result.get("kind") == "error" and result.get("step") and result.get("question"):
        return result["question"]
    return None


def run_llm_after(result: dict) -> bool:
    """Whether the LLM should speak after a tool result.

    Readouts that answer the question end the turn: the LLM has nothing to add and must not
    restate values. Intake questions and re-asks are spoken by the bridge from the core's text,
    so they end the turn too. Other errors let the LLM explain briefly.
    """
    kind = result.get("kind")
    if kind == "error":
        return intake_question(result) is None
    return False  # verified_utterance, readouts, or an intake hint (its question is spoken)


def result_for_llm(result: dict) -> dict:
    """What the LLM sees: everything except readout text it might be tempted to repeat."""
    spoken = [{"provenance_id": r["provenance_id"], "template_id": r["template_id"]} for r in readouts_of(result)]
    out: dict = {"kind": result.get("kind")}
    if spoken:
        out["spoken_to_user"] = spoken
        out["note"] = ALREADY_SPOKEN
    for k in ("step", "options", "done", "code", "message"):
        if k in result:
            out[k] = result[k]
    if (q := intake_question(result)) is not None:
        out["asked_by_core"] = q
        out["note"] = (out.get("note", "") + " The core has asked the crew member this question itself. "
                       "Say nothing now; pass their reply to answer_symptom_intake for this step.").strip()
    return out


# ---- pipeline glue ------------------------------------------------------------------------


class CoreBridge:
    def __init__(
        self,
        tools: HealthTools,
        speak: Callable[[str], Awaitable[None]],
        send_to_client: Callable[[dict], Awaitable[None]],
        session_id: str = "",
        speak_plain: Callable[[str], Awaitable[None]] | None = None,
    ):
        self.tools = tools
        self.speak = speak  # speaks text verbatim, as a verified readout (with the earcon)
        self.speak_plain = speak_plain or speak  # speaks the core's questions verbatim (no earcon)
        self.send_to_client = send_to_client
        self.session_id = session_id
        self.last_user_text: str | None = None
        self.user_turns = 0  # user messages seen in the context
        self._intake_start_turn = 0  # user turn in which the current intake started
        self._intake_answers = 0  # intake answers accepted since then
        self._screened_turns = 0
        # Acknowledged escalations are history; open ones are announced when the session starts.
        self._seen_escalations: set[int] = {
            e.id for e in tools.core.store.escalations(tools.operator) if e.status != "raised"
        }
        # Measurements finished before the session are history; later ones are read out.
        self._seen_measurements: set[int] = {
            m.id for m in tools.core.store.measurements(tools.operator, "complete", limit=100000)
        }

    def close(self) -> None:
        """End of session: an intake left open is cancelled, so the next session starts clean."""
        core, op = self.tools.core, self.tools.operator
        with self.tools.lock:
            if core.intake_status(op)["active"]:
                core.cancel_intake(op)
                logger.info(f"[{self.session_id}] open symptom intake cancelled at session end")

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

    def screen(self, messages: list) -> list[dict]:
        """Screen the newest user message for red flags, once per message. Returns readouts to speak."""
        users = user_messages(messages)
        if len(users) <= self._screened_turns:
            return []
        self._screened_turns = len(users)
        with self.tools.lock:
            readouts = [r.to_dict() for r in self.tools.core.screen_words(self.tools.operator, users[-1])]
        self._seen_escalations |= {e.id for e in self.tools.core.store.escalations(self.tools.operator)}
        if readouts:
            logger.warning(f"[{self.session_id}] red flag in crew words {users[-1]!r}")
        return readouts

    def note_context(self, messages: list) -> None:
        users = user_messages(messages)
        self.user_turns = len(users)
        self.last_user_text = users[-1] if users else None

    async def deliver(self, readouts: list[dict], speak: Callable[[str], Awaitable[None]] | None = None) -> None:
        for ro in readouts:
            await self.send_to_client({"type": "choana-readout", **{k: ro[k] for k in ("provenance_id", "template_id", "text", "values", "profile_ref", "ts")}})
            await (speak or self.speak)(ro["text"])

    async def call(self, name: str, args: dict) -> dict:
        """Run one tool call for the LLM; speak any readouts; return the raw result."""
        core, op = self.tools.core, self.tools.operator
        if name == "answer_symptom_intake":
            status = core.intake_status(op)
            step = status["step"] if status["active"] else None
            answer = str(args.get("answer", ""))
            reason = check_intake_answer(
                step, answer, self.user_turns, self._intake_start_turn, self._intake_answers, self.last_user_text
            )
            if reason:
                logger.warning(f"[{self.session_id}] intake {step}={answer!r} refused: {reason} (crew said {self.last_user_text!r})")
                core.store.audit(core.clock.now(), "llm", "intake_rejected", step=step, answer=answer, reason=reason)
                return self._reask({"kind": "error", "code": "needs_crew_words", "message": reason}, step)
        result = self.tools.call(name, args)
        if name == "answer_symptom_intake" and result.get("kind") == "error" and result.get("code") == "invalid_value":
            result = self._reask(result, core.intake_status(op)["step"])
        # If the crew member already named the symptom, the core takes it from their words.
        if (
            name == "start_symptom_intake"
            and result.get("kind") == "hint"
            and (cat := core.category_in_words(self.last_user_text or "")) is not None
        ):
            first = self.tools.call("answer_symptom_intake", {"answer": cat})
            if first.get("kind") == "hint":
                logger.info(f"[{self.session_id}] intake category {cat!r} taken from crew words")
                self._intake_start_turn, self._intake_answers = self.user_turns, 1
                result = first
                name = "_auto_category"
        if result.get("kind") == "hint":
            if name == "start_symptom_intake":
                self._intake_start_turn, self._intake_answers = self.user_turns, 0
            elif name == "answer_symptom_intake":
                self._intake_answers += 1
        logger.info(f"[{self.session_id}] tool {name}({args}) -> {result.get('kind')} {result.get('code', '')}")
        await self.deliver(readouts_of(result))
        if (question := intake_question(result)) is not None:
            await self.send_to_client({"type": "choana-prompt", "step": result.get("step"), "text": question})
            await self.speak_plain(question)
        self._seen_escalations |= {e.id for e in core.store.escalations(op)}
        return result

    def _reask(self, result: dict, step: str | None) -> dict:
        """Attach the core's own question for the current step, to be re-asked verbatim."""
        if not step or step in ("logged", "cancelled"):
            return result
        if step == "confirm":
            return {**result, "step": step, "question": "Please answer yes or no: is the read-back right?"}
        h = self.tools.core._prompt(step)
        return {**result, "step": step, "question": "Sorry, I didn't get that. " + spoken_question(step, h.prompt, h.options)}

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
        raised while it is open (e.g. a critical vital). Also read out on-demand measurements
        (blood pressure) as they complete."""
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
                done = [m for m in core.store.measurements(op, "complete") if m.id not in self._seen_measurements]
                results = [core.measurement_readout(m.id, "core").to_dict() for m in done]
            for e in new:
                self._seen_escalations.add(e.id)
            if readouts:
                logger.info(f"[{self.session_id}] announcing {len(readouts)} new escalation(s)")
                await self.deliver(readouts)
            self._seen_measurements |= {m.id for m in done}
            if results:
                logger.info(f"[{self.session_id}] reading out {len(results)} completed measurement(s)")
                await self.deliver(results)


def make_user_words_tap(bridge: CoreBridge, mark_verified: Callable[[str], None] | None = None):
    """A processor for between the user aggregator and the LLM: screens each new user message
    for red flags and speaks any escalation before the LLM's reply."""
    from pipecat.frames.frames import LLMContextFrame, TTSSpeakFrame
    from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

    class UserWordsTap(FrameProcessor):
        async def process_frame(self, frame, direction: FrameDirection):
            await super().process_frame(frame, direction)
            if isinstance(frame, LLMContextFrame) and direction == FrameDirection.DOWNSTREAM:
                readouts = bridge.screen(frame.context.get_messages())

                async def speak_now(text: str) -> None:
                    if mark_verified:
                        mark_verified(text)
                    await self.push_frame(TTSSpeakFrame(text=text, append_to_context=False, text_type="verified"))

                await bridge.deliver(readouts, speak=speak_now)
            await self.push_frame(frame, direction)

    return UserWordsTap(name="UserWordsTap")
