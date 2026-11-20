"""Symptom intake: a fixed sequence of steps, owned by the crew member who started it.

    category -> onset -> severity -> notes -> confirm -> logged
                                                    \\-> correct -> (the step to fix) -> confirm
    cancel at any step -> cancelled; no answer for INTAKE_TIMEOUT_S -> expired;
    a new intake while one is open -> set_aside. None of these logs anything.

Several symptoms named at once are queued and logged one at a time (lab F32).

Only the owner can answer, each answer is validated for the current step only, and nothing
is logged until the owner confirms a read-back rendered by the core. A pause, a repeat, or
someone else saying "yes" is never a confirmation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from choana.core.profile import Profile

STEPS = ("category", "onset", "severity", "notes", "confirm")
FINISHED = ("logged", "cancelled", "expired", "set_aside")
INTAKE_TIMEOUT_S = 90.0  # an intake left this long without an answer is not logged
# Which part of the read-back the crew member wants to change, from their words.
PARTS = {
    "category": ("symptom", "category", "wrong one", "not that"),
    "onset": ("start", "started", "when", "time", "onset", "ago"),
    "severity": ("severity", "how bad", "bad", "number", "score", "level", "out of"),
    "notes": ("note", "notes", "comment"),
}
YES = {"yes", "y", "confirm", "correct", "that's right"}
NO = {"no", "n", "wrong", "incorrect"}
NONE_NOTES = {"", "none", "no", "nothing", "skip"}
YES_WORDS = {"yes", "yeah", "yep", "yup", "correct", "right", "confirm", "confirmed", "affirmative"}
NO_WORDS = {"no", "nope", "not", "wrong", "incorrect", "negative"}
_NUMBER_WORDS = {w: i for i, w in enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"])}
MAX_NOTES = 500


class IntakeError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class Intake:
    owner: str
    started_ts: float
    step: str = "category"
    answers: dict = field(default_factory=dict)
    queue: list[str] = field(default_factory=list)  # further symptom categories to log after this one
    last_ts: float = 0.0  # last accepted answer (or the start)
    correcting: bool = False  # after the fix, go back to the read-back

    @property
    def finished(self) -> bool:
        return self.step in FINISHED


def _norm(s: str) -> str:
    return " ".join(str(s).strip().lower().replace("_", " ").split())


def parse_answer(profile: Profile, step: str, raw: str):
    """Validate one answer for one step. Raises IntakeError('invalid_value', ...) if it does not fit."""
    text = _norm(raw)
    if step == "category":
        for key, spec in profile.symptoms.items():
            if text in (_norm(key), _norm(spec.label)):
                return key
        raise IntakeError("invalid_value", f"unknown symptom category {raw!r}")
    if step == "onset":
        for key, phrase in profile.onset.items():
            if text in (_norm(key), _norm(phrase)):
                return key
        if (key := _onset_from_words(text)) in profile.onset:
            return key
        raise IntakeError("invalid_value", f"unknown onset {raw!r}")
    if step == "severity":
        text = re.sub(r"\b(out of|of|from \w+ to) (10|ten)\b", " ", text)  # "4 out of 10" is one number
        nums = set(re.findall(r"\b\d+\b", text)) | {str(v) for w, v in _NUMBER_WORDS.items() if re.search(rf"\b{w}\b", text)}
        if len(nums) != 1 or re.search(r"\d\.\d|-\s*\d", text):
            raise IntakeError("invalid_value", f"severity must be one whole number, got {raw!r}")
        n = int(nums.pop())
        if not profile.severity_min <= n <= profile.severity_max:
            raise IntakeError("invalid_value", f"severity must be {profile.severity_min} to {profile.severity_max}")
        return n
    if step == "notes":
        notes = str(raw).strip()
        n = _norm(notes).strip(".!,")
        if n in NONE_NOTES or (len(n.split()) <= 4 and re.match(r"(none|no|nope|nothing|skip|that's it|that's all)\b", n)):
            return ""
        if len(notes) > MAX_NOTES:
            raise IntakeError("invalid_value", f"notes are limited to {MAX_NOTES} characters")
        return notes
    if step == "correct":
        if re.search(r"\b(cancel|forget it|never mind|don't log)\b", text):
            return "cancel"
        if (part := part_in_words(text)) is not None:
            return part
        raise IntakeError("invalid_value", "say which part to change: the symptom, when it started, how bad it is, or the note")
    if step == "confirm":
        words = set(re.findall(r"[a-z']+", text))
        yes, no = bool(words & YES_WORDS) or text in YES, bool(words & NO_WORDS) or text in NO
        if no:  # any negation ("not right") means not confirmed: nothing is logged
            return False
        if yes:
            return True
        raise IntakeError("invalid_value", "answer yes or no")
    raise IntakeError("finished", f"intake is {step}")


def part_in_words(text: str) -> str | None:
    """Which read-back part the crew member names ("no, the note is wrong" -> notes), or None."""
    t = f" {_norm(text)} "
    for part, words in PARTS.items():
        if any(re.search(rf"\b{re.escape(w)}\b", t) for w in words):
            return part
    return None


def _onset_from_words(text: str) -> str | None:
    """Map everyday time phrases to an onset option. Deterministic; None if unclear."""
    t = f" {text} "
    if re.search(r"\b(day|days|yesterday|week|weeks|last night)\b", t):
        return "days"
    if re.search(r"\b(just now|right now|moment|minute|minutes|second|seconds)\b", t):
        return "just_now"
    if re.search(r"\b(an|one|1|half an|half|the last|past|about an|within the last) hour\b|\bhalf hour\b", t):
        return "within_hour"
    if re.search(r"\bhours\b|\bthis (morning|afternoon|evening)\b", t):
        return "hours"
    return None


def next_step(step: str) -> str:
    return STEPS[STEPS.index(step) + 1]
