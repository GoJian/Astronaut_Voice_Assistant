"""Verified readouts: operational sentences rendered by the core from typed data.

A VerifiedUtterance is the only way an operational fact (a value, a unit, a status, an age)
reaches the listener. The voice layer passes its text to TTS verbatim (Milestone 2); the LLM
never holds the number as free text it could misquote. Every number in `text` comes from
`values`, and every readout is stored under its provenance_id.

Renderers here are pure functions: typed data in, (template_id, text, values) out.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from choana.core.profile import VitalSpec


@dataclass(frozen=True)
class VerifiedUtterance:
    provenance_id: str
    template_id: str
    text: str
    values: dict[str, str]
    profile_ref: str
    ts: float

    def to_dict(self) -> dict:
        return {"kind": "verified_utterance", **asdict(self)}


@dataclass(frozen=True)
class Hint:
    """Conversational guidance the LLM may paraphrase: a question to ask, options to offer.

    Hints carry no operational facts. Facts travel in `readouts`.
    """

    step: str
    prompt: str
    options: list[str] = field(default_factory=list)
    readouts: list[VerifiedUtterance] = field(default_factory=list)
    done: bool = False

    def to_dict(self) -> dict:
        return {
            "kind": "hint",
            "step": self.step,
            "prompt": self.prompt,
            "options": self.options,
            "done": self.done,
            "readouts": [r.to_dict() for r in self.readouts],
        }


Rendered = tuple[str, str, dict[str, str]]  # template_id, text, values


def spoken_age(seconds: float) -> str:
    s = max(0, round(seconds))
    if s < 5:
        return "just now"
    if s < 90:
        n, unit = s, "second"
    elif s < 90 * 60:
        n, unit = round(s / 60), "minute"
    elif s < 36 * 3600:
        n, unit = round(s / 3600), "hour"
    else:
        n, unit = round(s / 86400), "day"
    return f"{n} {unit}{'' if n == 1 else 's'} ago"


def spoken_duration(seconds: float) -> str:
    s = max(5, seconds)  # a duration is never "just now"
    return spoken_age(s).removesuffix(" ago")


def _range_phrase(spec: VitalSpec, value: float) -> tuple[str, dict[str, str]]:
    lo, hi = spec.normal
    v = {"normal_low": spec.fmt(lo), "normal_high": spec.fmt(hi)}
    if value > hi:
        return f"Above the reference range of {v['normal_low']} to {v['normal_high']}.", v
    if value < lo:
        return f"Below the reference range of {v['normal_low']} to {v['normal_high']}.", v
    return "Within the reference range.", {}


def vital_current(spec: VitalSpec, value: float, age_s: float) -> Rendered:
    v = {"label": spec.label, "value": spec.fmt(value), "unit": spec.spoken_unit, "age": spoken_age(age_s)}
    phrase, rv = _range_phrase(spec, value)
    v.update(rv)
    text = f"{spec.label.capitalize()} {v['value']} {v['unit']}, measured {v['age']}. {phrase}"
    return "vital.current", text, v


def vital_stale(spec: VitalSpec, value: float, age_s: float) -> Rendered:
    v = {
        "label": spec.label,
        "value": spec.fmt(value),
        "unit": spec.spoken_unit,
        "age": spoken_age(age_s),
        "limit": spoken_duration(spec.max_age_s),
    }
    text = (
        f"No current {spec.label} reading. The last one was {v['value']} {v['unit']}, {v['age']}, "
        f"older than the {v['limit']} limit."
    )
    return "vital.stale", text, v


def vital_missing(spec: VitalSpec) -> Rendered:
    return "vital.missing", f"No {spec.label} reading on record.", {"label": spec.label}


def vital_fault_prefix(spec: VitalSpec, age_s: float) -> tuple[str, dict[str, str]]:
    # The implausible value itself is never spoken.
    age = spoken_age(age_s)
    return f"The latest {spec.label} reading, {age}, was rejected as a sensor fault.", {"fault_age": age}


def vital_trend(spec: VitalSpec, window_s: float, values: list[float], latest_age_s: float | None) -> Rendered:
    window = spoken_duration(window_s)
    if not values:
        return "trend.empty", f"No valid {spec.label} readings in the last {window}.", {"label": spec.label, "window": window}
    first, last = values[0], values[-1]
    width = spec.normal[1] - spec.normal[0]
    delta = last - first
    direction = "steady" if abs(delta) < 0.05 * width else ("rising" if delta > 0 else "falling")
    v = {
        "label": spec.label,
        "window": window,
        "count": str(len(values)),
        "first": spec.fmt(first),
        "last": spec.fmt(last),
        "unit": spec.spoken_unit,
        "direction": direction,
        "age": spoken_age(latest_age_s or 0),
    }
    text = (
        f"{spec.label.capitalize()} over the last {window}: {v['count']} readings, from {v['first']} to "
        f"{v['last']} {v['unit']}, {direction}. The latest was {v['age']}."
    )
    return "trend.summary", text, v


def escalation_raised(esc_id: int, reason: str, status: str) -> Rendered:
    # Status is stated as it is. There is no real recipient, so nothing is ever "delivered".
    state = "Not yet acknowledged." if status == "raised" else "Acknowledged."
    v = {"escalation_id": str(esc_id), "reason": reason, "status": status}
    return "escalation.status", f"Escalation {esc_id} to the crew medical officer: {reason}. {state}", v


def symptom_logged(label: str, onset_phrase: str, severity: int, sev_max: int) -> Rendered:
    v = {"label": label, "onset": onset_phrase, "severity": str(severity), "severity_max": str(sev_max)}
    return (
        "symptom.logged",
        f"Logged: {label}, started {onset_phrase}, severity {severity} out of {sev_max}.",
        v,
    )


def symptom_confirm(label: str, onset_phrase: str, severity: int, sev_max: int, notes: str) -> Rendered:
    v = {"label": label, "onset": onset_phrase, "severity": str(severity), "severity_max": str(sev_max), "notes": notes}
    extra = f' Note: "{notes}".' if notes else ""
    return (
        "symptom.confirm",
        f"About to log: {label}, started {onset_phrase}, severity {severity} out of {sev_max}.{extra} Is that right?",
        v,
    )
