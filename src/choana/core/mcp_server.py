"""MCP tool surface of the mission core's crew-health module.

Every client (the voice layer in Milestone 2, an L2 deliberation model, a future
speech-to-speech model) uses these same tools, so swapping the conversation model leaves
the safety logic untouched.

Rules for clients, also sent as the server's instructions:
  * A result of kind "verified_utterance" must be spoken or shown VERBATIM, with its
    provenance_id kept. Never paraphrase, round, or restate its numbers.
  * A result of kind "hint" is guidance (a question to ask, options); it may be paraphrased.
  * The operator's identity is bound to the session when the server starts. It is not a
    tool argument, so a model cannot claim to be someone else.
  * There is deliberately no tool to acknowledge escalations, edit or delete records, or
    change ranges. Those belong to the crew medical officer's text UI, not to a model.

    python -m choana.core.mcp_server                         # stdio, nominal scenario
    python -m choana.core.mcp_server --scenario fever --transport streamable-http --port 8765

The server runs the simulator in real time: before each call it catches up on the
readings due since the last call.
"""

from __future__ import annotations

import argparse
import functools
import threading

from mcp.server.mcpserver import MCPServer

from choana.core.health import HealthCore
from choana.core.intake import IntakeError
from choana.core.simulator import SCENARIOS, Simulator

INSTRUCTIONS = (
    "Choana mission core, crew-health module (simulated data, fictional reference ranges). "
    "Results with kind 'verified_utterance' must be read to the user verbatim; never paraphrase "
    "or restate their numbers. Results with kind 'hint' may be paraphrased. This system does not "
    "diagnose or give medical advice; escalations go to the crew medical officer."
)


def build_server(core: HealthCore, operator: str, sim: Simulator | None = None) -> MCPServer:
    if operator not in core.crew:
        raise ValueError(f"unknown operator {operator!r}")
    server = MCPServer(name="choana-core-health", instructions=INSTRUCTIONS, version="0.1")

    lock = threading.Lock()  # tools run in worker threads; the core is used one call at a time

    def sync() -> None:
        if sim is not None:
            sim.run_until(core.clock.now())

    def guarded(fn):
        """Serialize calls, and return refusals as structured errors rather than exceptions."""

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with lock:
                try:
                    return fn(*args, **kwargs)
                except IntakeError as e:
                    return {"kind": "error", "code": e.code, "message": str(e)}
                except PermissionError as e:
                    return {"kind": "error", "code": "forbidden", "message": str(e)}
                except (KeyError, ValueError) as e:
                    return {"kind": "error", "code": "invalid_argument", "message": str(e).strip('"')}

        return wrapper

    def intake_call(fn, *args) -> dict:
        return fn(*args).to_dict()

    @server.tool(description="All current vitals for the crew member, with freshness and range status.")
    @guarded
    def get_vitals() -> dict:
        sync()
        return {"readouts": [r.to_dict() for r in core.vitals(operator, operator)]}

    @server.tool(description=f"One vital. kind is one of: {', '.join(core.profile.vitals)}.")
    @guarded
    def get_vital(kind: str) -> dict:
        sync()
        return core.vital(kind, operator, operator).to_dict()

    @server.tool(description="How one vital has changed over the last `minutes` (default 30).")
    @guarded
    def get_trend(kind: str, minutes: float = 30) -> dict:
        sync()
        return core.trend(kind, minutes, operator, operator).to_dict()

    @server.tool(description="Begin a guided symptom intake. Returns the first question as a hint.")
    @guarded
    def start_symptom_intake() -> dict:
        return intake_call(core.start_intake, operator)

    @server.tool(
        description=(
            "Answer the current intake step with the crew member's own words for that step: a symptom "
            "category, an onset option, a severity number, notes, or yes/no to the read-back. Only "
            "pass 'yes' when the crew member has said yes to the exact read-back."
        )
    )
    @guarded
    def answer_symptom_intake(answer: str) -> dict:
        return intake_call(core.answer_intake, operator, answer)

    @server.tool(description="Cancel the symptom intake in progress. Nothing is logged.")
    @guarded
    def cancel_symptom_intake() -> dict:
        return intake_call(core.cancel_intake, operator)

    @server.tool(description="Symptoms on record for the crew member.")
    @guarded
    def list_symptoms() -> dict:
        return {"readouts": [r.to_dict() for r in core.symptoms(operator, operator)]}

    @server.tool(description="Escalations to the crew medical officer and their status.")
    @guarded
    def list_escalations() -> dict:
        sync()
        return {"readouts": [r.to_dict() for r in core.escalations(operator, operator)]}

    @server.tool(description="A handoff summary for the crew medical officer. Not a diagnosis.")
    @guarded
    def draft_health_summary() -> dict:
        sync()
        return core.summary(operator, operator).to_dict()

    return server


def main() -> None:
    ap = argparse.ArgumentParser(description="Choana mission core MCP server (crew health, simulated)")
    ap.add_argument("--scenario", default="nominal", choices=list(SCENARIOS))
    ap.add_argument("--operator", default="CM-1")
    ap.add_argument("--db", default=":memory:")
    ap.add_argument("--transport", default="stdio", choices=["stdio", "streamable-http"])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()

    from choana.core.store import Store

    core = HealthCore(Store(a.db))
    sim = Simulator(core, a.scenario)
    server = build_server(core, a.operator, sim)
    if a.transport == "stdio":
        server.run("stdio")
    else:
        server.run("streamable-http", host=a.host, port=a.port)


if __name__ == "__main__":
    main()
