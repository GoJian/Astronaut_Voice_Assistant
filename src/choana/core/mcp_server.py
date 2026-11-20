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

from mcp.server.mcpserver import MCPServer

from choana.core.health import HealthCore
from choana.core.simulator import SCENARIOS, Simulator
from choana.core.tools import HealthTools

INSTRUCTIONS = (
    "Choana mission core, crew-health module (simulated data, fictional reference ranges). "
    "Results with kind 'verified_utterance' must be read to the user verbatim; never paraphrase "
    "or restate their numbers. Results with kind 'hint' may be paraphrased. This system does not "
    "diagnose or give medical advice; escalations go to the crew medical officer."
)


def build_server(core: HealthCore, operator: str, sim: Simulator | None = None) -> MCPServer:
    tools = HealthTools(core, operator, sim)
    server = MCPServer(name="choana-core-health", instructions=INSTRUCTIONS, version="0.2")
    d = tools.specs  # descriptions come from the shared specs (choana.core.tools)

    # Explicit signatures so MCP derives each input schema; every body delegates to HealthTools,
    # which holds the lock and turns refusals into {"kind": "error", ...}.
    @server.tool(description=d["get_vitals"].description)
    def get_vitals() -> dict:
        return tools.call("get_vitals")

    @server.tool(description=d["get_vital"].description + f" kind: {', '.join(core.profile.vitals)}.")
    def get_vital(kind: str) -> dict:
        return tools.call("get_vital", {"kind": kind})

    @server.tool(description=d["get_trend"].description)
    def get_trend(kind: str, minutes: float = 30) -> dict:
        return tools.call("get_trend", {"kind": kind, "minutes": minutes})

    @server.tool(description=d["start_symptom_intake"].description)
    def start_symptom_intake() -> dict:
        return tools.call("start_symptom_intake")

    @server.tool(description=d["answer_symptom_intake"].description)
    def answer_symptom_intake(answer: str) -> dict:
        return tools.call("answer_symptom_intake", {"answer": answer})

    @server.tool(description=d["cancel_symptom_intake"].description)
    def cancel_symptom_intake() -> dict:
        return tools.call("cancel_symptom_intake")

    @server.tool(description=d["list_symptoms"].description)
    def list_symptoms() -> dict:
        return tools.call("list_symptoms")

    @server.tool(description=d["list_escalations"].description)
    def list_escalations() -> dict:
        return tools.call("list_escalations")

    @server.tool(description=d["draft_health_summary"].description)
    def draft_health_summary() -> dict:
        return tools.call("draft_health_summary")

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
