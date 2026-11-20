"""Symptom intake: a fixed sequence of steps, owned by the crew member who started it.

    category -> onset -> severity -> notes -> confirm -> logged
                                                    \\-> cancelled ("no" or cancel at any step)

Only the owner can answer, each answer is validated for the current step only, and nothing
is logged until the owner confirms a read-back rendered by the core. A pause, a repeat, or
someone else saying "yes" is never a confirmation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from choana.core.profile import Profile

STEPS = ("category", "onset", "severity", "notes", "confirm")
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

    @property
    def finished(self) -> bool:
        return self.step in ("logged", "cancelled")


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
        nums = set(re.findall(r"\b\d+\b", text)) | {str(v) for w, v in _NUMBER_WORDS.items() if re.search(rf"\b{w}\b", text)}
        if len(nums) != 1 or re.search(r"\d\.\d|-\s*\d", text):
            raise IntakeError("invalid_value", f"severity must be one whole number, got {raw!r}")
        n = int(nums.pop())
        if not profile.severity_min <= n <= profile.severity_max:
            raise IntakeError("invalid_value", f"severity must be {profile.severity_min} to {profile.severity_max}")
        return n
    if step == "notes":
        notes = str(raw).strip()
        if _norm(notes) in NONE_NOTES:
            return ""
        if len(notes) > MAX_NOTES:
            raise IntakeError("invalid_value", f"notes are limited to {MAX_NOTES} characters")
        return notes
    if step == "confirm":
        words = set(re.findall(r"[a-z']+", text))
        yes, no = bool(words & YES_WORDS) or text in YES, bool(words & NO_WORDS) or text in NO
        if no:  # any negation ("not right") means not confirmed: nothing is logged
            return False
        if yes:
            return True
        raise IntakeError("invalid_value", "answer yes or no")
    raise IntakeError("finished", f"intake is {step}")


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
