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
    preface: str = ""  # said by the core before the prompt ("Next: headache.")

    def to_dict(self) -> dict:
        return {
            "kind": "hint",
            "step": self.step,
            "preface": self.preface,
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
    # The id is in the values (and on the panel), not spoken: it added words, not meaning.
    v = {"escalation_id": str(esc_id), "reason": reason, "status": status}
    return "escalation.status", f"Escalated to the crew medical officer: {reason}. {state}", v


def escalation_reminder(names: list[str]) -> Rendered:
    """One short line for escalations already read out in full: no reasons, no values."""
    v = {"count": str(len(names)), "names": "; ".join(names)}
    joined = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return "escalation.reminder", f"Still open with the crew medical officer, not yet acknowledged: {joined}.", v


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


def measured_when(age_s: float) -> str:
    """When a reading was taken, coarse enough to group continuous sensors: they report every
    10 to 60 seconds, so "in the last minute" is true of all of them and reads as one phrase."""
    return "in the last minute" if age_s < 60 else spoken_age(age_s)


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


Row = tuple[VitalSpec, str, "float | None", "float | None"]


def _items(rows: list[Row], devices: dict | None) -> list[tuple[str, list[str], str, list[Row]]]:
    """(label, kinds, status, rows): vitals from one on-demand measurement (systolic and
    diastolic pressure) are spoken as one item, by the device's label, when they share a
    status and a time."""
    out, done = [], set()
    by_kind = {spec.kind: (spec, st, val, age) for spec, st, val, age in rows}
    for spec, status, _value, age in rows:
        if spec.kind in done:
            continue
        dev = (devices or {}).get(spec.device)
        # Only one on-demand measurement yields its vitals together (systolic and diastolic).
        group = [by_kind[k] for k in (dev.vitals if dev and dev.on_demand else ()) if k in by_kind]
        same = len(group) > 1 and all(
            g[1] == status and (g[3] is None) == (age is None) and (age is None or measured_when(g[3]) == measured_when(age))
            for g in group
        )
        if same and status in ("normal", "stale", "missing"):
            out.append((dev.label, [g[0].kind for g in group], status, group))
            done |= {g[0].kind for g in group}
        else:
            out.append((spec.label, [spec.kind], status, [by_kind[spec.kind]]))
            done.add(spec.kind)
    return out


def vitals_overview(rows: list[Row], devices: dict | None = None) -> Rendered:
    """One readout for all vitals: what needs attention, then which vitals are in range and
    when each was measured.

    rows: (spec, status, last valid value or None, its age in seconds or None), where status is
    normal | high | low | stale | missing | fault (HealthCore.status). The judgement is the
    profile's, made by the core. Values are stated only for vitals outside the normal state;
    every vital is named, with the time of its reading.
    """
    v: dict[str, str] = {}
    notes, ok = [], []
    for label, kinds, status, group in _items(rows, devices):
        spec, _, value, age = group[0]
        k = spec.kind
        if age is not None:
            for g in group:
                v[f"{g[0].kind}.age"] = measured_when(g[3])
        on_demand = bool(devices and spec.device in devices and devices[spec.device].on_demand)
        if status in ("high", "low"):
            lo, hi = spec.normal
            v |= {f"{k}.value": spec.fmt(value), f"{k}.low": spec.fmt(lo), f"{k}.high": spec.fmt(hi)}
            word = "above" if status == "high" else "below"
            notes.append(
                f"{label.capitalize()} is {word} range at {v[f'{k}.value']} {spec.spoken_unit}, measured "
                f"{v[f'{k}.age']}; reference {v[f'{k}.low']} to {v[f'{k}.high']}."
            )
        elif status == "stale":
            extra = " It can be measured on request." if on_demand else ""
            notes.append(f"No current {label} reading; the last one was {spoken_age(age or 0)}.{extra}")
        elif status == "missing":
            extra = " It can be measured on request." if on_demand else ""
            notes.append(f"No {label} reading on record.{extra}")
        elif status == "fault":
            notes.append(f"The {label} sensor reported a fault.")
        else:
            ok.append((label, v[f"{k}.age"]))
    # The in-range vitals, grouped by when they were measured, in profile order.
    whens: dict[str, list[str]] = {}
    for label, when in ok:
        whens.setdefault(when, []).append(label)
    measured = "; ".join(f"{_join(names)} measured {when}" for when, names in whens.items())
    if not notes:
        text = f"All vitals are current and within their reference ranges. {measured[0].upper()}{measured[1:]}."
    elif ok:
        text = " ".join(notes) + f" Within range: {measured}."
    else:
        text = " ".join(notes)
    v["attention_count"] = str(len(notes))
    return "vitals.overview", text, v


def measurement_started(device_label: str, duration_s: float) -> Rendered:
    d = spoken_duration(duration_s)
    v = {"device": device_label, "duration": d}
    return "measurement.started", f"{device_label.capitalize()} measurement started. It takes about {d}; the result will be read out.", v


def measurement_pending(device_label: str, age_s: float) -> Rendered:
    v = {"device": device_label, "started": spoken_age(age_s)}
    return "measurement.pending", f"A {device_label} measurement is already under way, started {v['started']}.", v


def measurement_continuous(device_label: str) -> Rendered:
    v = {"device": device_label}
    return "measurement.continuous", f"That vital comes from the {device_label}, which reports continuously; no measurement is needed.", v


def measurement_result(device_label: str, rows: list[tuple[VitalSpec, float]], age_s: float) -> Rendered:
    """The readings of one completed on-demand measurement, each with its range verdict."""
    v: dict[str, str] = {"device": device_label, "age": spoken_age(age_s)}
    parts, verdicts = [], []
    for spec, value in rows:
        v[f"{spec.kind}.value"] = spec.fmt(value)
        parts.append(f"{spec.label} {spec.fmt(value)}")
        phrase, rv = _range_phrase(spec, value)
        v |= {f"{spec.kind}.{n}": x for n, x in rv.items()}
        verdicts.append((spec.label, phrase))
    unit = rows[0][0].spoken_unit if rows else ""
    if all(p == "Within the reference range." for _, p in verdicts):
        verdict = "Both within the reference range." if len(rows) == 2 else "Within the reference range."
    else:
        verdict = " ".join(f"{label.capitalize()}: {p[0].lower()}{p[1:]}" for label, p in verdicts)
    text = f"{device_label.capitalize()} measurement complete, {v['age']}: {', '.join(parts)} {unit}. {verdict}"
    return "measurement.result", text, v
