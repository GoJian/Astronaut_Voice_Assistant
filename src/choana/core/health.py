"""The crew-health module of the mission core (L0). Deterministic: no machine learning.

It owns the vitals, their freshness and range status, symptom entries, escalations, and
every operational sentence about them (verified readouts). Clients (the text UI now, the
voice layer through MCP in Milestone 2) call it; none of them can write a value, a status,
or a confirmation except through these methods.

Authority:
  crew member   reads their own record, logs symptoms through the intake
  cmo           (simulated crew medical officer) also acknowledges escalations
  sensor/sim    ingests readings
Nobody can edit or delete a stored reading or symptom.
"""

from __future__ import annotations

import re
import uuid

from choana.core import readouts as R
from choana.core.clock import SystemClock
from choana.core.intake import INTAKE_TIMEOUT_S, Intake, IntakeError, next_step, parse_answer, part_in_words
from choana.core.profile import Profile, VitalSpec, load_profile
from choana.core.readouts import Hint, VerifiedUtterance
from choana.core.store import Reading, Store

REMIND_AFTER_S = 600.0  # an open escalation read out in full is then only briefly reminded, at most this often
CHECK_TIMEOUT_S = 60.0  # a check question not answered within this is dropped
FUTURE_TOLERANCE_S = 5.0  # a reading stamped further in the future than this is rejected
CMO = "cmo"


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


class HealthCore:
    def __init__(
        self,
        store: Store | None = None,
        profile: Profile | None = None,
        clock=None,
        crew: dict[str, str] | None = None,
    ):
        self.store = store or Store()
        self.profile = profile or load_profile()
        self.clock = clock or SystemClock()
        # Fictional crew roster: id -> display name.
        self.crew = crew or {"CM-1": "Crew member 1 (fictional)"}
        self._intakes: dict[str, Intake] = {}
        self._checks: dict[str, tuple[str, float]] = {}  # crew_id -> (red-flag category, asked at)
        self._announced: dict[int, float] = {}  # escalation id -> when last read out (full or reminder)

    # ---- helpers --------------------------------------------------------------------
    def _spec(self, kind: str) -> VitalSpec:
        try:
            return self.profile.vitals[kind]
        except KeyError:
            raise KeyError(f"unknown vital {kind!r}; known: {', '.join(self.profile.vitals)}") from None

    def _check_crew(self, crew_id: str) -> None:
        if crew_id not in self.crew:
            raise PermissionError(f"unknown crew member {crew_id!r}")

    def _emit(self, rendered: R.Rendered, actor: str) -> VerifiedUtterance:
        template_id, text, values = rendered
        now = self.clock.now()
        ro = VerifiedUtterance(
            provenance_id="ro-" + uuid.uuid4().hex[:12],
            template_id=template_id,
            text=text,
            values=values,
            profile_ref=self.profile.ref,
            ts=now,
        )
        self.store.add_readout(ro.provenance_id, now, template_id, ro.profile_ref, text, values)
        self.store.audit(now, actor, "readout", provenance_id=ro.provenance_id, template_id=template_id)
        return ro

    # ---- ingest ---------------------------------------------------------------------
    def ingest(self, kind: str, value: float, ts: float | None = None, crew_id: str = "CM-1", source: str = "sim") -> dict:
        """Store one reading. Implausible values are kept (flagged) but never reported as values."""
        spec = self._spec(kind)
        self._check_crew(crew_id)
        now = self.clock.now()
        ts = now if ts is None else float(ts)
        if ts > now + FUTURE_TOLERANCE_S:
            self.store.audit(now, source, "reading_rejected", kind=kind, reason="future timestamp", reading_ts=ts)
            raise ValueError(f"reading timestamp {ts} is in the future (now {now})")
        # Stored at the profile's display precision, so the value that is spoken is exactly
        # the value the range and critical checks used (89.6 is never spoken as "90, below 90").
        value = round(float(value), spec.decimals)
        lo, hi = spec.plausible
        quality = "valid" if lo <= value <= hi else "implausible"
        rid = self.store.add_reading(ts, crew_id, kind, value, source, quality)
        result = {"reading_id": rid, "quality": quality, "escalation_id": None}
        if quality == "valid":
            result["escalation_id"] = self._check_critical(spec, crew_id, value, ts)
        return result

    def _check_critical(self, spec: VitalSpec, crew_id: str, value: float, ts: float) -> int | None:
        clo, chi = spec.critical
        if clo <= value <= chi:
            return None
        # One escalation per episode: raise again only after a reading back inside the limits.
        last = [e for e in self.store.escalations(crew_id) if e.cause == "vital" and e.cause_key == spec.kind]
        if last:
            back_inside = any(
                clo <= r.value <= chi for r in self.store.readings_since(crew_id, spec.kind, last[-1].ts)
            )
            if last[-1].status == "raised" or not back_inside:
                return None
        side = "above" if value > chi else "below"
        reason = (
            f"{spec.label} {spec.fmt(value)} {spec.spoken_unit}, {side} the critical limit of "
            f"{spec.fmt(chi if value > chi else clo)}"
        )
        esc_id = self.store.add_escalation(ts, crew_id, "vital", spec.kind, reason)
        self.store.audit(self.clock.now(), "core", "escalation_raised", escalation_id=esc_id, cause="vital", kind=spec.kind)
        return esc_id

    # ---- vitals ---------------------------------------------------------------------
    def vital(self, kind: str, crew_id: str = "CM-1", actor: str = "CM-1") -> VerifiedUtterance:
        spec = self._spec(kind)
        self._check_crew(crew_id)
        now = self.clock.now()
        valid = self.store.latest(crew_id, kind, "valid")
        newest = self.store.latest(crew_id, kind)
        if valid is None:
            rendered = R.vital_missing(spec)
        elif now - valid.ts > spec.max_age_s:
            rendered = R.vital_stale(spec, valid.value, now - valid.ts)
        else:
            rendered = R.vital_current(spec, valid.value, now - valid.ts)
        if newest is not None and newest.quality == "implausible" and (valid is None or newest.ts > valid.ts):
            prefix, pv = R.vital_fault_prefix(spec, now - newest.ts)
            tid, text, values = rendered
            rendered = (tid + "+fault", f"{prefix} {text}", {**values, **pv})
        if self.device(kind).on_demand and rendered[0] in ("vital.stale", "vital.missing"):
            tid, text, values = rendered
            rendered = (tid, f"{text} It can be measured on request.", values)
        return self._emit(rendered, actor)

    def vitals_overview(self, crew_id: str = "CM-1", actor: str = "CM-1") -> VerifiedUtterance:
        """All vitals in one readout: those needing attention by name and value, then a verdict."""
        self._check_crew(crew_id)
        now = self.clock.now()
        rows = []
        for kind, spec in self.profile.vitals.items():
            valid = self.store.latest(crew_id, kind, "valid")
            rows.append(
                (spec, self.status(kind, crew_id), valid.value if valid else None, (now - valid.ts) if valid else None)
            )
        return self._emit(R.vitals_overview(rows, self.profile.devices), actor)

    def vitals(self, crew_id: str = "CM-1", actor: str = "CM-1") -> list[VerifiedUtterance]:
        return [self.vital(kind, crew_id, actor) for kind in self.profile.vitals]

    def status(self, kind: str, crew_id: str = "CM-1") -> str:
        """Machine-readable status: current | stale | missing | fault, plus range for current."""
        spec = self._spec(kind)
        now = self.clock.now()
        valid = self.store.latest(crew_id, kind, "valid")
        newest = self.store.latest(crew_id, kind)
        if newest is not None and newest.quality == "implausible" and (valid is None or newest.ts > valid.ts):
            return "fault"
        if valid is None:
            return "missing"
        if now - valid.ts > spec.max_age_s:
            return "stale"
        lo, hi = spec.normal
        return "high" if valid.value > hi else "low" if valid.value < lo else "normal"

    def trend(self, kind: str, minutes: float = 30, crew_id: str = "CM-1", actor: str = "CM-1") -> VerifiedUtterance:
        spec = self._spec(kind)
        now = self.clock.now()
        window = float(minutes) * 60
        rows: list[Reading] = self.store.readings_since(crew_id, kind, now - window)
        latest_age = now - rows[-1].ts if rows else None
        return self._emit(R.vital_trend(spec, window, [r.value for r in rows], latest_age), actor)

    # ---- on-demand measurements -------------------------------------------------------
    def device(self, kind_or_device: str):
        """The device for a vital kind, or a device by id."""
        if kind_or_device in self.profile.devices:
            return self.profile.devices[kind_or_device]
        return self.profile.devices[self._spec(kind_or_device).device]

    def request_measurement(self, kind: str, operator: str, crew_id: str | None = None) -> tuple[VerifiedUtterance, int | None]:
        """Ask the device that measures `kind` for a new measurement. Continuous devices need
        none. Returns the readout and the measurement id (None if nothing was requested)."""
        crew_id = crew_id or operator
        self._check_crew(crew_id)
        dev = self.device(kind)
        now = self.clock.now()
        if not dev.on_demand:
            return self._emit(R.measurement_continuous(dev.label), operator), None
        pending = [m for m in self.store.measurements(crew_id, "pending") if m.device == dev.id]
        if pending:
            return self._emit(R.measurement_pending(dev.label, now - pending[-1].ts), operator), pending[-1].id
        mid = self.store.add_measurement(now, crew_id, dev.id, operator)
        self.store.audit(now, operator, "measurement_requested", measurement_id=mid, device=dev.id)
        return self._emit(R.measurement_started(dev.label, dev.duration_s), operator), mid

    def pending_measurements(self, crew_id: str | None = None):
        return self.store.measurements(crew_id, "pending")

    def complete_measurement(self, mid: int, values: dict[str, float], ts: float, source: str) -> None:
        """Device side: store the readings of a requested measurement and mark it complete."""
        m = [x for x in self.store.measurements(status="pending", limit=1000) if x.id == mid]
        if not m:
            raise KeyError(f"no pending measurement {mid}")
        for kind, value in values.items():
            self.ingest(kind, value, ts=ts, crew_id=m[0].crew_id, source=source)
        self.store.complete_measurement(mid, ts)
        self.store.audit(self.clock.now(), source, "measurement_complete", measurement_id=mid)

    def measurement_readout(self, mid: int, actor: str = "core") -> VerifiedUtterance:
        m = [x for x in self.store.measurements(limit=1000) if x.id == mid]
        if not m or m[0].status != "complete":
            raise KeyError(f"no completed measurement {mid}")
        dev = self.profile.devices[m[0].device]
        rows = []
        for kind in dev.vitals:
            r = [x for x in self.store.readings_since(m[0].crew_id, kind, m[0].done_ts) if x.ts == m[0].done_ts]
            if r:
                rows.append((self._spec(kind), r[-1].value))
        if not rows:  # the device returned only implausible values
            return self._emit((
                "measurement.fault",
                f"The {dev.label} measurement was rejected as a sensor fault. It can be measured again on request.",
                {"device": dev.label},
            ), actor)
        return self._emit(R.measurement_result(dev.label, rows, self.clock.now() - m[0].done_ts), actor)

    # ---- history (display) ------------------------------------------------------------
    def history(self, kind: str, minutes: float = 60, crew_id: str = "CM-1") -> dict:
        """Readings of one vital for a display, formatted at the profile's precision. Faults are
        listed as faults, without their value."""
        spec = self._spec(kind)
        self._check_crew(crew_id)
        now = self.clock.now()
        rows = self.store.history(crew_id, kind, now - float(minutes) * 60)
        return {
            "kind": kind,
            "label": spec.label,
            "unit": spec.unit,
            "now": now,
            "minutes": minutes,
            "normal": [spec.fmt(spec.normal[0]), spec.fmt(spec.normal[1])],
            "critical": [spec.fmt(spec.critical[0]), spec.fmt(spec.critical[1])],
            "acquisition": self.device(kind).acquisition,
            "readings": [
                {"ts": r.ts, "value": spec.fmt(r.value) if r.quality == "valid" else None, "quality": r.quality, "source": r.source}
                for r in rows
            ],
        }

    # ---- symptoms: intake -----------------------------------------------------------
    def _label(self, category: str) -> str:
        return self.profile.symptoms[category].label

    def _prompt(self, step: str, category: str | None = None) -> Hint:
        """The core's question for a step. The symptom is named once, in a preface ("Logging
        eye irritation."), not inside every question (lab F32)."""
        p = self.profile
        if step == "category":
            return Hint("category", "What's the symptom?", [s.label for s in p.symptoms.values()])
        if step == "onset":
            return Hint("onset", "When did it start?", list(p.onset.values()))
        if step == "severity":
            return Hint("severity", f"How bad is it, from {p.severity_min} to {p.severity_max}?")
        if step == "notes":
            return Hint("notes", "Anything else to note? Say none to skip.")
        if step == "correct":
            return Hint(
                "correct",
                "What should I change: the symptom, when it started, how bad it is, or the note? Or say cancel.",
                ["the symptom", "when it started", "how bad it is", "the note", "cancel"],
            )
        return Hint(step, "")

    def _intake(self, operator: str) -> Intake | None:
        """The operator's open intake, expiring it first if it has waited too long."""
        it = self._intakes.get(operator)
        if it is None or it.finished:
            return None
        now = self.clock.now()
        if now - it.last_ts > INTAKE_TIMEOUT_S:
            it.step = "expired"
            self.store.audit(now, operator, "intake_expired", category=it.answers.get("category"), idle_s=round(now - it.last_ts))
            return None
        return it

    def _unfinished_phrase(self, it: Intake) -> str:
        cat = it.answers.get("category")
        return f"The unfinished entry for {self._label(cat)}" if cat else "The unfinished symptom entry"

    def start_intake(self, operator: str, categories: list[str] | None = None) -> Hint:
        """Start a symptom intake. `categories`: symptoms the core found in the crew member's own
        words; the first is logged now, the rest are queued. An intake already open is set
        aside (not logged), and the crew member is told so."""
        self._check_crew(operator)
        now = self.clock.now()
        preface = []
        current = self._intake(operator)
        if current is not None:
            current.step = "set_aside"
            self.store.audit(now, operator, "intake_set_aside", category=current.answers.get("category"))
            preface.append(f"{self._unfinished_phrase(current)} was set aside and not logged.")
        cats = [c for c in dict.fromkeys(categories or []) if c in self.profile.symptoms]
        # Red flags first: they escalate as soon as they are named.
        cats.sort(key=lambda c: not self.profile.symptoms[c].red_flag)
        it = Intake(owner=operator, started_ts=now, last_ts=now)
        self._intakes[operator] = it
        self.store.audit(now, operator, "intake_started", categories=cats)
        if not cats:
            h = self._prompt("category")
            return Hint(h.step, h.prompt, h.options, preface=" ".join(preface))
        if len(cats) > 1:
            names = [self._label(c) for c in cats]
            preface.append(f"I heard {_join(names)}. I'll log them one at a time, starting with {names[0]}.")
        it.queue = cats[1:]
        hint = self._accept(it, operator, "category", cats[0], now)
        if len(cats) > 1:  # the "I heard ..." preface already names the first symptom
            return Hint(hint.step, hint.prompt, hint.options, hint.readouts, hint.done, " ".join(preface))
        return Hint(hint.step, hint.prompt, hint.options, hint.readouts, hint.done, " ".join([*preface, hint.preface]))

    def intake_status(self, operator: str) -> dict:
        it = self._intake(operator)
        last = self._intakes.get(operator)
        return {
            "active": it is not None,
            "step": it.step if it else (last.step if last else None),
            "category": (it or last).answers.get("category") if (it or last) else None,
            "queue": list(it.queue) if it else [],
        }

    def answer_intake(self, operator: str, value: str, crew_id: str | None = None) -> Hint:
        """Answer the current step. `operator` is who is speaking; only the intake's owner may answer."""
        crew_id = crew_id or operator
        last = self._intakes.get(crew_id)
        it = self._intake(crew_id)
        now = self.clock.now()
        if it is None:
            if last is not None and last.step == "expired":
                raise IntakeError(
                    "expired",
                    f"{self._unfinished_phrase(last)} timed out after {int(INTAKE_TIMEOUT_S)} seconds without an answer "
                    "and was not logged. Start a new one to log it.",
                )
            raise IntakeError("no_intake", "no symptom intake in progress")
        if operator != it.owner:
            self.store.audit(now, operator, "intake_rejected", reason="not owner", owner=it.owner, step=it.step)
            raise IntakeError("not_owner", f"only {it.owner} can answer this intake")
        try:
            parsed = parse_answer(self.profile, it.step, value)
        except IntakeError as e:
            self.store.audit(now, operator, "intake_rejected", reason=str(e), step=it.step)
            raise
        return self._accept(it, operator, it.step, parsed, now, raw=value)

    def _accept(self, it: Intake, operator: str, step: str, parsed, now: float, raw: str = "") -> Hint:
        self.store.audit(now, operator, "intake_answer", step=step, value=parsed)
        it.last_ts = now
        readouts: list[VerifiedUtterance] = []

        if step == "confirm":
            if not parsed:
                # "No" is a correction, not a cancellation (lab F32): ask what to change, or go
                # straight to the part the crew member named.
                part = part_in_words(raw)
                if part is None:
                    it.step = "correct"
                    return self._prompt("correct")
                return self._goto(it, part)
            return self._log(it, operator, now)

        if step == "correct":
            if parsed == "cancel":
                return self._cancel(it, operator, now)
            return self._goto(it, parsed)

        it.answers[step] = parsed
        if step == "category" and self.profile.symptoms[parsed].red_flag:
            # Red flags escalate now, not at the end of the intake (once per open escalation).
            spec = self.profile.symptoms[parsed]
            esc_id = self._raise_symptom(it.owner, parsed, f"{spec.label} reported", now)
            if esc_id is not None:
                readouts.append(self._emit(R.escalation_raised(esc_id, f"{spec.label} reported", "raised"), "core"))

        it.step = "confirm" if it.correcting else next_step(step)
        if it.step == "confirm":
            readouts.append(self._readback(it))
            return Hint("confirm", "Ask the crew member to confirm: yes or no.", ["yes", "no"], readouts)
        hint = self._prompt(it.step, it.answers.get("category"))
        named = f"Logging {self._label(parsed)}." if step == "category" and parsed != "other" else ""
        return Hint(hint.step, hint.prompt, hint.options, readouts, preface=named)

    def _readback(self, it: Intake) -> VerifiedUtterance:
        a = it.answers
        return self._emit(
            R.symptom_confirm(self._label(a["category"]), self.profile.onset[a["onset"]], a["severity"], self.profile.severity_max, a["notes"]),
            "core",
        )

    def _goto(self, it: Intake, part: str) -> Hint:
        it.step, it.correcting = part, True
        h = self._prompt(part, it.answers.get("category"))
        return Hint(h.step, h.prompt, h.options, preface="Okay.")

    def _log(self, it: Intake, operator: str, now: float) -> Hint:
        a = it.answers
        spec = self.profile.symptoms[a["category"]]
        sid = self.store.add_symptom(now, it.owner, a["category"], a["onset"], a["severity"], a["notes"], operator, spec.red_flag)
        it.step = "logged"
        self.store.audit(now, operator, "symptom_logged", symptom_id=sid)
        ro = self._emit(R.symptom_logged(spec.label, self.profile.onset[a["onset"]], a["severity"], self.profile.severity_max), "core")
        return self._next_queued(it, operator, now, [ro])

    def _next_queued(self, it: Intake, operator: str, now: float, readouts: list[VerifiedUtterance]) -> Hint:
        """After one symptom is logged, go on to the next one the crew member named."""
        if not it.queue:
            return Hint("logged", "", readouts=readouts, done=True)
        nxt = Intake(owner=it.owner, started_ts=now, last_ts=now, queue=it.queue[1:])
        self._intakes[it.owner] = nxt
        hint = self._accept(nxt, operator, "category", it.queue[0], now)
        return Hint(hint.step, hint.prompt, hint.options, [*readouts, *hint.readouts], preface=f"Next: {self._label(it.queue[0])}.")

    def _cancel(self, it: Intake, operator: str, now: float) -> Hint:
        it.step = "cancelled"
        self.store.audit(now, operator, "intake_cancelled", category=it.answers.get("category"), queued=it.queue)
        also = f" Also not logged: {_join([self._label(c) for c in it.queue])}." if it.queue else ""
        return Hint("cancelled", f"Not logged.{also} Start again whenever you like.", done=True)

    def expire_intake(self, operator: str, reason: str) -> str | None:
        """Set aside an open intake the conversation has moved on from. Returns what to tell the
        crew member, or None if there was none."""
        it = self._intake(operator)
        if it is None:
            return None
        it.step = "set_aside"
        self.store.audit(self.clock.now(), operator, "intake_set_aside", category=it.answers.get("category"), reason=reason)
        return f"{self._unfinished_phrase(it)} was set aside and not logged. Say if you want to log it."

    def _raise_symptom(self, crew_id: str, category: str, reason: str, now: float) -> int | None:
        if self.store.open_escalation(crew_id, "symptom", category):
            return None
        esc_id = self.store.add_escalation(now, crew_id, "symptom", category, reason)
        self.store.audit(now, "core", "escalation_raised", escalation_id=esc_id, cause="symptom", category=category)
        return esc_id

    @staticmethod
    def _words_text(text: str) -> str:
        """Lowercase words, apostrophes dropped ("couldn't" and "couldnt" match), padded with spaces."""
        return " " + " ".join(re.sub(r"[^\w ]", " ", text.lower().replace("’", "").replace("'", "")).split()) + " "

    @classmethod
    def _w(cls, phrase: str) -> str:
        return cls._words_text(phrase).strip()

    def categories_in_words(self, text: str) -> list[str]:
        """The symptom categories named in the crew member's words, in the order they said them."""
        t = self._words_text(text)
        found = []
        for cat, spec in self.profile.symptoms.items():
            if cat == "other":
                continue
            names = [self._w(n) for n in (spec.label.split(" or ")[0], cat.replace("_", " "), *spec.phrases, *spec.words)]
            hits = [t.find(f" {n} ") for n in names if f" {n} " in t]
            if hits:
                found.append((min(hits), cat))
        return [c for _, c in sorted(found)]

    def category_in_words(self, text: str) -> str | None:
        cats = self.categories_in_words(text)
        return cats[0] if cats else None

    def screen_words(self, crew_id: str, text: str) -> list[VerifiedUtterance]:
        """Deterministic red-flag check on what the crew member said (speech or typed).

        A red-flag phrase escalates at once, whatever the conversation model does. A clear
        negation just before it ("no chest pain", "don't have chest pain") skips it; anything
        else, hypotheticals included, errs on the side of escalating.
        """
        self._check_crew(crew_id)
        t = " " + " ".join(text.lower().replace("’", "'").split()) + " "
        out = []
        now = self.clock.now()
        for cat, spec in self.profile.symptoms.items():
            for phrase in spec.phrases:
                i = t.find(phrase)
                if i < 0:
                    continue
                before = t[max(0, i - 24) : i].split()[-3:]
                if any(w in ("no", "not", "don't", "dont", "never", "without", "haven't", "isn't") for w in before):
                    continue
                reason = f'possible {spec.label}, from the words "{phrase}"'
                esc_id = self._raise_symptom(crew_id, cat, reason, now)
                if esc_id is not None:
                    out.append(self._emit(R.escalation_raised(esc_id, reason, "raised"), "core"))
                break
        return out

    # ---- check questions: yes/no asked by the core -----------------------------------
    def check_in_words(self, crew_id: str, text: str) -> str | None:
        """A red-flag check word in the crew member's words, without a red-flag phrase (speech
        recognition drops words like "can't": "I feel like... breathe very well", lab F32).
        The core then asks its own yes/no question. Negations do not skip a check: "not
        breathing well" is a reason to ask. Names of vitals ("breathing rate") are ignored.
        Returns the question to ask, or None."""
        self._check_crew(crew_id)
        t = self._words_text(text)
        for spec in self.profile.vitals.values():
            t = t.replace(f" {spec.label} ", " ")
        for name in ("breathing rate", "breath rate", "heart rate", "blood pressure", "blood oxygen", "oxygen level"):
            t = t.replace(f" {name} ", " ")
        for cat, spec in self.profile.symptoms.items():
            if not spec.check_words or self.store.open_escalation(crew_id, "symptom", cat):
                continue
            if any(f" {self._w(w)} " in t for w in spec.check_words):
                return self._ask_check(crew_id, cat, "words")
        return None

    def _ask_check(self, crew_id: str, category: str, why: str) -> str:
        now = self.clock.now()
        self._checks[crew_id] = (category, now)
        self.store.audit(now, "core", "check_asked", category=category, why=why)
        return self.profile.symptoms[category].check_question

    def check_after_escalation(self, esc_id: int) -> str:
        """What the core asks after announcing an escalation: the related red flag's check
        question for a vital (low oxygen: "Are you having trouble breathing?"), otherwise how
        the crew member feels."""
        e = next(x for x in self.store.escalations() if x.id == esc_id)
        if e.cause == "vital":
            rel = self.profile.vitals[e.cause_key].related_symptom
            if rel and not self.store.open_escalation(e.crew_id, "symptom", rel):
                return "How are you feeling? " + self._ask_check(e.crew_id, rel, f"escalation {esc_id}")
        return "How are you feeling right now?"

    def pending_check(self, crew_id: str) -> str | None:
        c = self._checks.get(crew_id)
        if c and self.clock.now() - c[1] <= CHECK_TIMEOUT_S:
            return c[0]
        return None

    def answer_check(self, crew_id: str, text: str) -> tuple[str | None, list[VerifiedUtterance]]:
        """The crew member's reply to a pending check question: ("yes", [escalation]), ("no", []),
        or (None, []) if there was no check or the reply was not a yes or no. A hedge ("a bit",
        "I think so") counts as yes, and so does a reply with both: it errs on escalating."""
        cat = self.pending_check(crew_id)
        self._checks.pop(crew_id, None)
        if cat is None:
            return None, []
        t = self._words_text(text)
        yes = re.search(r" (yes|yeah|yep|yup|a bit|a little|kind of|sort of|i think so|maybe|somewhat|i am|i do) ", t)
        no = re.search(r" (no|nope|not really|im fine|i am fine|im okay|im ok|nah) ", t)
        now = self.clock.now()
        if not yes and not no:
            self.store.audit(now, crew_id, "check_unanswered", category=cat)
            return None, []
        if no and not yes:
            self.store.audit(now, crew_id, "check_answered", category=cat, answer="no")
            return "no", []
        self.store.audit(now, crew_id, "check_answered", category=cat, answer="yes")
        spec = self.profile.symptoms[cat]
        reason = f"{spec.label}, confirmed by the crew member when asked"
        esc_id = self._raise_symptom(crew_id, cat, reason, now)
        return "yes", [self._emit(R.escalation_raised(esc_id, reason, "raised"), "core")] if esc_id else []

    def cancel_intake(self, operator: str) -> Hint:
        it = self._intake(operator)
        if it is None:
            raise IntakeError("no_intake", "no symptom intake in progress")
        return self._cancel(it, operator, self.clock.now())

    def symptoms(self, crew_id: str = "CM-1", actor: str = "CM-1") -> list[VerifiedUtterance]:
        out = []
        for s in self.store.symptoms(crew_id):
            spec = self.profile.symptoms[s.category]
            _, text, values = R.symptom_logged(spec.label, self.profile.onset[s.onset], s.severity, self.profile.severity_max)
            age = R.spoken_age(self.clock.now() - s.ts)
            out.append(self._emit(("symptom.entry", f"{text[:-1]}, logged {age}.", {**values, "logged": age}), actor))
        return out

    # ---- escalations ----------------------------------------------------------------
    def escalations(self, crew_id: str | None = None, actor: str = "CM-1", open_only: bool = False) -> list[VerifiedUtterance]:
        rows = self.store.escalations(crew_id, "raised" if open_only else None)
        return [self._emit(R.escalation_raised(e.id, e.reason, e.status), actor) for e in rows]

    def empty_readout(self, what: str, actor: str = "CM-1") -> VerifiedUtterance:
        """'No symptoms on record.' and the like: an empty answer is still a verified answer."""
        texts = {"symptoms": "No symptoms on record.", "escalations": "No escalations on record."}
        return self._emit((f"list.empty.{what}", texts[what], {}), actor)

    # ---- announcing open escalations, without repeating them (lab F33) ---------------
    def mark_announced(self, esc_ids) -> None:
        now = self.clock.now()
        for i in esc_ids:
            self._announced[int(i)] = now

    def _short_name(self, e) -> str:
        if e.cause == "vital":
            spec = self.profile.vitals[e.cause_key]
            return f"{'low' if 'below' in e.reason else 'high'} {spec.label}"
        return self.profile.symptoms[e.cause_key].label

    def unannounced_escalations(self, crew_id: str):
        return [e for e in self.store.escalations(crew_id, "raised") if e.id not in self._announced]

    def open_escalation_readouts(self, crew_id: str, actor: str = "core", remind_after_s: float = REMIND_AFTER_S) -> list[VerifiedUtterance]:
        """Open escalations, said once in full; after that one short reminder line, at most every
        `remind_after_s` (0: always). Marks what it returns as announced."""
        now = self.clock.now()
        open_ = self.store.escalations(crew_id, "raised")
        new = [e for e in open_ if e.id not in self._announced]
        old = [e for e in open_ if e.id in self._announced and now - self._announced[e.id] >= remind_after_s]
        out = [self._emit(R.escalation_raised(e.id, e.reason, e.status), actor) for e in new]
        if old:
            out.append(self._emit(R.escalation_reminder([self._short_name(e) for e in old]), actor))
        self.mark_announced(e.id for e in [*new, *old])
        return out

    def escalation_readout(self, esc_id: int, actor: str = "core") -> VerifiedUtterance:
        match = [e for e in self.store.escalations() if e.id == esc_id]
        if not match:
            raise KeyError(f"no escalation {esc_id}")
        return self._emit(R.escalation_raised(esc_id, match[0].reason, match[0].status), actor)

    def acknowledge(self, esc_id: int, actor: str, role: str) -> VerifiedUtterance:
        now = self.clock.now()
        if role != CMO:
            self.store.audit(now, actor, "ack_rejected", escalation_id=esc_id, role=role)
            raise PermissionError("only the crew medical officer can acknowledge an escalation")
        match = [e for e in self.store.escalations() if e.id == esc_id]
        if not match:
            raise KeyError(f"no escalation {esc_id}")
        self.store.acknowledge_escalation(esc_id, actor, now)
        self.store.audit(now, actor, "escalation_acknowledged", escalation_id=esc_id)
        return self._emit(R.escalation_raised(esc_id, match[0].reason, "acknowledged"), actor)

    # ---- display snapshot -------------------------------------------------------------
    def snapshot(self, crew_id: str = "CM-1") -> dict:
        """Structured state for a crew display (the web panel). Values are formatted at the
        profile's precision, exactly as readouts state them. Display polling is not audited
        per read (it would flood the log); spoken readouts are."""
        self._check_crew(crew_id)
        now = self.clock.now()
        vitals = []
        for kind, spec in self.profile.vitals.items():
            valid = self.store.latest(crew_id, kind, "valid")
            vitals.append(
                {
                    "kind": kind,
                    "label": spec.label,
                    "unit": spec.unit,
                    "value": spec.fmt(valid.value) if valid else None,
                    "age_s": round(now - valid.ts, 1) if valid else None,
                    "max_age_s": spec.max_age_s,
                    "normal": [spec.fmt(spec.normal[0]), spec.fmt(spec.normal[1])],
                    "status": self.status(kind, crew_id),
                    "device": spec.device,
                    "acquisition": self.device(kind).acquisition,
                }
            )
        pending = {m.device: round(now - m.ts, 1) for m in self.store.measurements(crew_id, "pending")}
        escalations = [
            {"id": e.id, "reason": e.reason, "status": e.status, "ts": e.ts, "age_s": round(now - e.ts, 1), "ack_by": e.ack_by}
            for e in self.store.escalations(crew_id)
        ]
        symptoms = [
            {
                "label": self.profile.symptoms[s.category].label,
                "notes": s.notes,
                "ts": s.ts,
                "onset": self.profile.onset[s.onset],
                "severity": s.severity,
                "red_flag": s.red_flag,
                "age_s": round(now - s.ts, 1),
            }
            for s in self.store.symptoms(crew_id)
        ]
        return {
            "profile": self.profile.ref,
            "now": now,
            "disclaimer": self.profile.disclaimer,
            "crew_id": crew_id,
            "crew": self.crew[crew_id],
            "vitals": vitals,
            "escalations": escalations,
            "symptoms": symptoms,
            "devices": {
                d.id: {"label": d.label, "acquisition": d.acquisition, "duration_s": d.duration_s, "pending_s": pending.get(d.id)}
                for d in self.profile.devices.values()
            },
            "intake": self.intake_status(crew_id),
        }

    # ---- summary --------------------------------------------------------------------
    def summary(self, crew_id: str = "CM-1", actor: str = "CM-1") -> VerifiedUtterance:
        """A handoff summary for the crew medical officer, assembled from readouts. Not a diagnosis."""
        vitals = self.vitals(crew_id, actor)
        symptoms = self.symptoms(crew_id, actor)
        escs = self.escalations(crew_id, actor)
        parts = [r.text for r in vitals]
        parts += [r.text for r in symptoms] or ["No symptoms logged."]
        parts += [r.text for r in escs] or ["No escalations."]
        name = self.crew[crew_id]
        text = f"Health summary for {name}. " + " ".join(parts) + f" {self.profile.disclaimer}"
        values: dict[str, str] = {"crew": name}
        for r in [*vitals, *symptoms, *escs]:
            values.update({f"{r.provenance_id}.{k}": v for k, v in r.values.items()})
        return self._emit(("summary.handoff", text, values), actor)
