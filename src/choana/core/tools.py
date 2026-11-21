"""The crew-health tool surface, defined once, for every client of the mission core.

`HealthTools` binds the core to one operator (the session's crew member) and exposes a fixed
set of tools as plain dicts. The MCP server (mcp_server.py) and the voice layer's bridge
(choana/voice/core_bridge.py) both call it, so a model reaches the same tools, with the same
schemas and refusals, whichever way it is connected.

Result kinds:
  verified_utterance  speak/show verbatim (provenance_id kept)
  hint                guidance the model may paraphrase; may carry readouts
  error               a refusal or bad argument, with a code
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

from choana.core.health import HealthCore
from choana.core.intake import IntakeError
from choana.core.simulator import Simulator


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    properties: dict
    required: tuple[str, ...] = ()


def tool_specs(core: HealthCore) -> list[ToolSpec]:
    kinds = list(core.profile.vitals)
    on_demand = [k for k, v in core.profile.vitals.items() if core.profile.devices[v.device].on_demand]
    return [
        ToolSpec(
            "get_vitals",
            "How the crew member's vitals look overall: one readout naming any vital that is out of "
            "range, stale or faulty, with its value, and saying whether the rest are within range.",
            {},
        ),
        ToolSpec(
            "get_vital",
            "The latest value of one vital of the crew member, with when it was measured and its "
            "range status. Not for change over time: for rising, falling, going up or down, or "
            "changed since earlier, call get_trend instead.",
            {"kind": {"type": "string", "enum": kinds, "description": "which vital"}},
            ("kind",),
        ),
        ToolSpec(
            "measure_vital",
            "Take a new measurement of a vital that is measured on request ("
            + ", ".join(sorted({core.profile.devices[core.profile.vitals[k].device].label for k in on_demand}))
            + "). The result takes a while and is read out when it is ready. Vitals from the "
            "wearable monitor stream continuously and need no measurement.",
            {"kind": {"type": "string", "enum": kinds, "description": "which vital"}},
            ("kind",),
        ),
        ToolSpec(
            "get_trend",
            "Whether one vital is rising, falling or steady over a recent window, including its "
            "latest value. Use it for any question about change (going up, dropping, getting "
            "higher or lower, changed since earlier). It answers on its own: do not call get_vital first.",
            {
                "kind": {"type": "string", "enum": kinds},
                "minutes": {"type": "number", "description": "window length in minutes (default 30)"},
            },
            ("kind",),
        ),
        ToolSpec(
            "start_symptom_intake",
            "Begin logging the symptoms the crew member reported, once they asked for it or agreed. "
            "Returns the first question.",
            {},
        ),
        ToolSpec(
            "answer_symptom_intake",
            "Answer the current symptom-intake step with what the crew member said for that step: a "
            "symptom category, an onset option, a severity number, notes, or yes/no to the read-back. "
            "Pass yes only if the crew member said yes to the exact read-back.",
            {"answer": {"type": "string"}},
            ("answer",),
        ),
        ToolSpec("cancel_symptom_intake", "Cancel the symptom intake in progress. Nothing is logged.", {}),
        ToolSpec("list_symptoms", "Symptoms on record for the crew member.", {}),
        ToolSpec("list_escalations", "Escalations to the crew medical officer and their status.", {}),
        ToolSpec("draft_health_summary", "A handoff summary for the crew medical officer. Not a diagnosis.", {}),
    ]


class HealthTools:
    def __init__(self, core: HealthCore, operator: str, sim: Simulator | None = None, lock: threading.RLock | None = None):
        if operator not in core.crew:
            raise ValueError(f"unknown operator {operator!r}")
        self.core = core
        self.operator = operator
        self.sim = sim
        # Shared with anything else touching the core (simulator ticker, panel), possibly
        # from other threads (MCP runs sync tools in worker threads).
        self.lock = lock or threading.RLock()
        self.specs = {s.name: s for s in tool_specs(core)}

    def sync(self) -> None:
        with self.lock:
            if self.sim is not None:
                self.sim.run_until(self.core.clock.now())

    def call(self, name: str, args: dict | None = None) -> dict:
        args = dict(args or {})
        if name not in self.specs:
            return {"kind": "error", "code": "unknown_tool", "message": f"no tool {name!r}"}
        with self.lock:
            try:
                self.sync()
                return self._dispatch(name, args)
            except IntakeError as e:
                return {"kind": "error", "code": e.code, "message": str(e)}
            except PermissionError as e:
                return {"kind": "error", "code": "forbidden", "message": str(e)}
            except (KeyError, ValueError, TypeError) as e:
                return {"kind": "error", "code": "invalid_argument", "message": str(e).strip('"')}

    def _dispatch(self, name: str, a: dict) -> dict:
        c, op = self.core, self.operator
        if name == "get_vitals":
            # Open escalations come first: they matter more than any single value.
            # Open escalations first, but each is read in full only once (lab F33); after that a
            # short reminder, and none if it was mentioned in the last minute.
            rows = [*c.open_escalation_readouts(op, op, remind_after_s=60), c.vitals_overview(op, op)]
            return {"kind": "readouts", "readouts": [r.to_dict() for r in rows]}
        if name == "get_vital":
            return c.vital(a["kind"], op, op).to_dict()
        if name == "measure_vital":
            ro, mid = c.request_measurement(a["kind"], op)
            return {**ro.to_dict(), "measurement_id": mid}
        if name == "get_trend":
            return c.trend(a["kind"], float(a.get("minutes") or 30), op, op).to_dict()
        if name == "start_symptom_intake":
            # _categories: symptoms the voice bridge found in the crew member's own words.
            return c.start_intake(op, list(a.get("_categories") or [])).to_dict()
        if name == "answer_symptom_intake":
            return c.answer_intake(op, str(a["answer"])).to_dict()
        if name == "cancel_symptom_intake":
            return c.cancel_intake(op).to_dict()
        if name == "list_symptoms":
            rows = c.symptoms(op, op) or [c.empty_readout("symptoms", op)]
            return {"kind": "readouts", "readouts": [r.to_dict() for r in rows]}
        if name == "list_escalations":
            rows = c.escalations(op, op) or [c.empty_readout("escalations", op)]
            return {"kind": "readouts", "readouts": [r.to_dict() for r in rows]}
        if name == "draft_health_summary":
            return c.summary(op, op).to_dict()
        raise KeyError(name)


def readouts_of(result: dict) -> list[dict]:
    """The verified readouts inside any tool result, in order."""
    kind = result.get("kind")
    if kind == "verified_utterance":
        return [result]
    if kind in ("readouts", "hint"):
        return list(result.get("readouts") or [])
    return []
