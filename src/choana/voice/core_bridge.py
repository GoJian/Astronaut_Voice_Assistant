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
from dataclasses import dataclass, field

from loguru import logger

from choana.core.health import REMIND_AFTER_S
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
    """What the core says after an intake result (its question, with any preface), or None."""
    kind, step = result.get("kind"), result.get("step")
    if kind == "hint" and not result.get("done") and step != "confirm" and result.get("prompt"):
        q = spoken_question(step, result["prompt"], result.get("options") or [])
        return f"{result['preface']} {q}" if result.get("preface") else q
    if kind == "hint" and result.get("done") and step == "cancelled" and result.get("prompt"):
        return result["prompt"]
    if kind == "error" and step and result.get("question"):
        return result["question"]
    if kind == "error" and result.get("code") == "expired":
        return result.get("message")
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
    for k in ("step", "options", "done", "code", "message", "note"):
        if k in result:
            out[k] = result[k]
    if (q := intake_question(result)) is not None:
        out["asked_by_core"] = q
        out["note"] = (out.get("note", "") + " The core has asked the crew member this question itself. "
                       "Say nothing now; pass their reply to answer_symptom_intake for this step.").strip()
    return out


# ---- pipeline glue ------------------------------------------------------------------------

CREW_WORD_STEPS = ("onset", "severity", "notes", "confirm", "correct")

# Words that show the crew member agreed to log a symptom, or asked for it (lab F34: after
# tool-only turns the LLM started the intake on "My stomach is not feeling great.", and the
# intake then took "Yes, please log it." as the onset).
CONSENT_WORDS = {"yes", "yeah", "yep", "yup", "sure", "ok", "okay", "alright", "please", "affirmative",
                 "log", "record", "note", "track"}
CONSENT_PHRASES = ("go ahead", "do it", "do that", "write it down", "write that down", "add it", "add that", "all right")
NEEDS_CONSENT = (
    "Nothing was started: the crew member described a symptom but has not asked to log it. "
    "Offer to log it in one short sentence; call start_symptom_intake after they agree."
)


def crew_agreed_to_log(text: str | None) -> bool:
    """Whether the crew member's own words agree to logging or ask for it. Unknown words
    (no message seen, e.g. the text UI) do not block."""
    if text is None:
        return True
    t = text.lower().replace("’", "'")
    return bool(set(re.findall(r"[a-z']+", t)) & CONSENT_WORDS) or any(p in t for p in CONSENT_PHRASES)
# An open intake is set aside after this many user turns AND this long without progress.
# Turns alone were too fragile: hesitant speech arrives as several short turns (lab F33).
INTAKE_IDLE_TURNS = 3
INTAKE_IDLE_S = 45.0


@dataclass
class TurnPlan:
    readouts: list[dict] = field(default_factory=list)  # verified readouts to speak first
    say: list[str] = field(default_factory=list)  # the core's own words (questions, notices)
    run_llm: bool = True  # False: the core asked a question; the LLM waits for the answer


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
        self._last_intake_turn = 0  # user turn of the last intake progress
        self._last_intake_ts = 0.0  # and when it was
        self.recent_user_text: list[str] = []  # the last two user messages
        self.context = None  # the LLM context, once the first user turn passes the tap
        self._check_turn = -1  # user turn that answered a core check question
        self._checked_yes: str | None = None  # the red flag they said yes to, in that turn
        self._screened_turns = 0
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
        return self.plan_turn(messages).readouts

    def plan_turn(self, messages: list) -> TurnPlan:
        """What the core does with a new user message, before the LLM sees it (once per message):

        1. a reply to the core's pending check question: yes escalates;
        2. red-flag phrases escalate at once;
        3. otherwise a red-flag check word makes the core ask its yes/no question, and the LLM
           does not answer this turn (lab F32: "I feel like... breathe very well");
        4. an intake that the conversation left three turns ago is set aside, and the crew
           member is told so.
        """
        users = user_messages(messages)
        if len(users) <= self._screened_turns:
            return TurnPlan()
        self._screened_turns = len(users)
        self.note_context(messages)
        core, op, text = self.tools.core, self.tools.operator, users[-1]
        plan = TurnPlan()
        with self.tools.lock:
            checked = core.pending_check(op)
            answer, ros = core.answer_check(op, text)
            plan.readouts += [r.to_dict() for r in ros]
            if answer is not None:
                self._check_turn = self.user_turns
                self._checked_yes = checked if answer == "yes" else None
            flags = core.screen_words(op, text)
            plan.readouts += [r.to_dict() for r in flags]
            if answer is None and not flags and (q := core.check_in_words(op, text)) is not None:
                plan.say.append(q)
                plan.run_llm = False
            if (
                not plan.readouts
                and plan.run_llm
                and answer is None  # not while the core is checking on a red flag
                and core.intake_status(op)["active"]
                and self.user_turns - self._last_intake_turn >= INTAKE_IDLE_TURNS
                and core.clock.now() - self._last_intake_ts >= INTAKE_IDLE_S
                and (notice := core.expire_intake(op, f"{INTAKE_IDLE_TURNS} turns without an answer")) is not None
            ):
                plan.say.insert(0, notice)
        self._mark_spoken(plan.readouts)
        if plan.readouts or plan.say:
            logger.warning(f"[{self.session_id}] core on crew words {text!r}: check={answer} readouts={len(plan.readouts)} say={plan.say}")
        return plan

    def note_context(self, messages: list) -> None:
        users = user_messages(messages)
        self.user_turns = len(users)
        self.last_user_text = users[-1] if users else None
        self.recent_user_text = users[-2:]

    def _mark_spoken(self, readouts: list[dict]) -> None:
        """Escalations spoken here are not announced again (the core keeps track, across
        sessions). Only those actually spoken: marking every escalation seen silenced one still
        waiting to be announced when the crew member spoke first (lab F32)."""
        self.tools.core.mark_announced(
            int(r["values"]["escalation_id"]) for r in readouts if r.get("template_id") == "escalation.status"
        )

    def tell_llm(self, readouts: list[dict]) -> None:
        """Note in the LLM context what the core has just said aloud, so the LLM's next reply
        follows it (lab F32: after a breathing escalation the LLM, unaware of it, talked about
        the symptom log). The values are said not to be repeated; the output guard enforces it."""
        if self.context is None or not readouts:
            return
        said = " ".join(f'"{r["text"]}"' for r in readouts)
        self.context.add_message({
            "role": "developer",
            "content": f"The mission core has just said this to the crew member, verbatim: {said} "
            "Do not repeat it or any value in it.",
        })

    async def deliver(
        self, readouts: list[dict], speak: Callable[[str], Awaitable[None]] | None = None, tell_llm: bool = True
    ) -> None:
        """Show and speak readouts. tell_llm: also note them in the LLM context (not needed for a
        tool's own readouts: the tool result tells the LLM)."""
        if tell_llm:
            self.tell_llm(readouts)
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
            if step is not None and self.user_turns == self._check_turn:
                # This message answered the core's check question ("Yes" to "Are you having
                # trouble breathing?"); it is not an intake answer (lab F32).
                return {"kind": "ignored", "step": step, "note": "That reply answered the core's own question, not this intake step. Respond to it; do not pass it to the intake."}
            if (
                step not in (None, "category")
                and self.user_turns == self._intake_start_turn
                and status["category"]
                and core.categories_in_words(answer) == [status["category"]]
            ):
                # The LLM restates the symptom the core already took from the crew member's words.
                return {"kind": "ignored", "step": step, "note": "The core already has the symptom and has asked the next question. Wait for the crew member."}
            if step in CREW_WORD_STEPS and self.last_user_text:
                # From the onset on, the core parses the crew member's own last message; the
                # LLM's version is not used (lab F32: for "Please log them." it passed "a day
                # or more ago"). The notes are their words, not a paraphrase.
                answer = self.last_user_text
                args = {"answer": answer}
            reason = check_intake_answer(
                step, answer, self.user_turns, self._intake_start_turn, self._intake_answers, self.last_user_text
            )
            if reason:
                logger.warning(f"[{self.session_id}] intake {step}={answer!r} refused: {reason} (crew said {self.last_user_text!r})")
                core.store.audit(core.clock.now(), "llm", "intake_rejected", step=step, answer=answer, reason=reason)
                return self._reask({"kind": "error", "code": "needs_crew_words", "message": reason}, step)
        just_checked_yes = bool(self._checked_yes) and self.user_turns - self._check_turn <= 1
        if (
            name == "start_symptom_intake"
            and not core.intake_status(op)["active"]
            and not just_checked_yes  # a hedged yes to a check question ("kind of") counts
            and not crew_agreed_to_log(self.last_user_text)
        ):
            logger.warning(f"[{self.session_id}] intake start refused: no agreement in {self.last_user_text!r}")
            core.store.audit(core.clock.now(), "llm", "intake_start_refused", said=self.last_user_text)
            return {"kind": "error", "code": "needs_consent", "message": NEEDS_CONSENT}
        if name == "start_symptom_intake":
            # The core finds the symptoms in the crew member's own words (all of them, lab
            # F32); the LLM's arguments are not used.
            cats = core.categories_in_words(" ".join(self.recent_user_text))
            if not cats and just_checked_yes:
                cats = [self._checked_yes]  # "Yes" to "Are you having trouble breathing?"
            args = {"_categories": cats}
        result = self.tools.call(name, args)
        if name == "answer_symptom_intake" and result.get("kind") == "error" and result.get("code") == "invalid_value":
            result = self._reask(result, core.intake_status(op)["step"])
        if result.get("kind") == "hint":
            if name == "start_symptom_intake":
                taken = 1 if result.get("step") != "category" else 0
                self._intake_start_turn, self._intake_answers = self.user_turns, taken
                if taken:
                    logger.info(f"[{self.session_id}] intake categories {args['_categories']} taken from crew words")
            elif name == "answer_symptom_intake":
                self._intake_answers += 1
            self._last_intake_turn = self.user_turns
            self._last_intake_ts = core.clock.now()
        logger.info(f"[{self.session_id}] tool {name}({args}) -> {result.get('kind')} {result.get('code', '')}")
        await self.deliver(readouts_of(result), tell_llm=False)
        if (question := intake_question(result)) is not None:
            await self.send_to_client({"type": "choana-prompt", "step": result.get("step"), "text": question})
            await self.speak_plain(question)
        self._mark_spoken(readouts_of(result))
        return result

    def _reask(self, result: dict, step: str | None) -> dict:
        """Attach the core's own question for the current step, to be re-asked verbatim."""
        if not step or step in ("logged", "cancelled", "expired", "set_aside"):
            return result
        if step == "confirm":
            return {**result, "step": step, "question": "Please answer yes or no: is the read-back right?"}
        core = self.tools.core
        h = core._prompt(step, core.intake_status(self.tools.operator)["category"])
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
        first = first_pass = True
        while True:
            await asyncio.sleep(3.0 if first else interval)  # let the greeting start first
            first = False
            self.tools.sync()
            with self.tools.lock:
                # Each escalation is read in full once (across sessions); at session start, those
                # already heard get one short reminder, at most every 10 minutes (lab F33).
                remind = REMIND_AFTER_S if first_pass else float("inf")
                readouts = [r.to_dict() for r in core.open_escalation_readouts(op, "core", remind_after_s=remind)]
                done = [m for m in core.store.measurements(op, "complete") if m.id not in self._seen_measurements]
                results = [core.measurement_readout(m.id, "core").to_dict() for m in done]
            first_pass = False
            new = [int(r["values"]["escalation_id"]) for r in readouts if r["template_id"] == "escalation.status"]
            if readouts:
                logger.info(f"[{self.session_id}] announcing {len(new)} new escalation(s), {len(readouts) - len(new)} reminder(s)")
                await self.deliver(readouts)
            if new:
                # Then the core checks on the crew member, once per new escalation (lab F32): for
                # low oxygen, "How are you feeling? Are you having trouble breathing?"
                with self.tools.lock:
                    follow = core.check_after_escalation(new[-1])
                await self.send_to_client({"type": "choana-prompt", "step": "check", "text": follow})
                await self.speak_plain(follow)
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
                bridge.context = frame.context
                plan = bridge.plan_turn(frame.context.get_messages())

                async def speak_now(text: str) -> None:
                    if mark_verified:
                        mark_verified(text)
                    await self.push_frame(TTSSpeakFrame(text=text, append_to_context=False, text_type="verified"))

                await bridge.deliver(plan.readouts, speak=speak_now)
                for line in plan.say:
                    await bridge.send_to_client({"type": "choana-prompt", "step": "check", "text": line})
                    # In the context, so the LLM knows what the crew member is answering next.
                    await self.push_frame(TTSSpeakFrame(text=line, append_to_context=True, text_type="core"))
                if not plan.run_llm:
                    return  # the core asked; the crew member's answer is the next turn
            await self.push_frame(frame, direction)

    return UserWordsTap(name="UserWordsTap")
