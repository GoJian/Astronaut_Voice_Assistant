"""Symptom intake: a fixed sequence of steps, owned by the crew member who started it.

    category -> onset -> severity -> notes -> confirm -> logged
                                                    \\-> cancelled ("no" or cancel at any step)

Only the owner can answer, each answer is validated for the current step only, and nothing
is logged until the owner confirms a read-back rendered by the core. A pause, a repeat, or
someone else saying "yes" is never a confirmation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from choana.core.profile import Profile

STEPS = ("category", "onset", "severity", "notes", "confirm")
YES = {"yes", "y", "confirm", "correct", "that's right"}
NO = {"no", "n", "wrong", "incorrect"}
NONE_NOTES = {"", "none", "no", "nothing", "skip"}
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
        raise IntakeError("invalid_value", f"unknown onset {raw!r}")
    if step == "severity":
        try:
            n = int(text)
        except ValueError:
            raise IntakeError("invalid_value", f"severity must be a whole number, got {raw!r}") from None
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
        if text in YES:
            return True
        if text in NO:
            return False
        raise IntakeError("invalid_value", "answer yes or no")
    raise IntakeError("finished", f"intake is {step}")


def next_step(step: str) -> str:
    return STEPS[STEPS.index(step) + 1]
