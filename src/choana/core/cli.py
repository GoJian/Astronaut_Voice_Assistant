"""Text UI for the mission core. Works with no network, no GPU and no language model.

    python -m choana.core                       # nominal scenario, 10 simulated minutes in
    python -m choana.core --scenario fever --warmup 30m
    python -m choana.core --db health.sqlite    # keep data in a file (default: memory)

Time is simulated: `advance 5m` moves the clock and the simulator emits the readings due.
Type `help` for commands.
"""

from __future__ import annotations

import argparse
import shlex
import sys
from collections.abc import Iterable

from choana.core.clock import VirtualClock
from choana.core.health import CMO, HealthCore
from choana.core.intake import IntakeError
from choana.core.readouts import Hint, VerifiedUtterance
from choana.core.simulator import SCENARIOS, Simulator
from choana.core.store import Store

HELP = """\
commands
  vitals                     all vitals, with freshness and range
  vital <kind>               one vital: {kinds}
  trend <kind> [minutes]     trend over a window (default 30)
  advance <n>[s|m|h]         move simulated time forward; readings arrive
  scenario <name>            switch scenario: {scenarios}
  symptom                    log a symptom (guided; 'cancel' to stop)
  symptoms                   symptoms on record
  escalations                escalations and their status
  role crew|cmo              act as the crew member or the crew medical officer
  ack <id>                   acknowledge an escalation (cmo only)
  summary                    handoff summary for the crew medical officer
  show <provenance_id>       a stored readout, with its values
  audit [n]                  the last n audit entries (default 15)
  help | quit
"""


def parse_duration(s: str) -> float:
    unit = s[-1].lower()
    if unit.isdigit():
        return float(s)
    n = float(s[:-1])
    return n * {"s": 1, "m": 60, "h": 3600}[unit]


class TextUI:
    def __init__(self, core: HealthCore, sim: Simulator, out=sys.stdout):
        self.core = core
        self.sim = sim
        self.out = out
        self.role = "crew"
        self.crew_id = next(iter(core.crew))
        self.in_intake = False

    @property
    def actor(self) -> str:
        return CMO if self.role == "cmo" else self.crew_id

    def say(self, line: str = "") -> None:
        print(line, file=self.out)

    def show(self, items: Iterable[VerifiedUtterance] | VerifiedUtterance) -> None:
        if isinstance(items, VerifiedUtterance):
            items = [items]
        for ro in items:
            # The escalation number is not spoken, but the medical officer acknowledges by it.
            num = f"#{ro.values['escalation_id']} " if "escalation_id" in ro.values else ""
            self.say(f"  [VERIFIED {ro.provenance_id}] {num}{ro.text}")

    def show_hint(self, h: Hint) -> None:
        self.show(h.readouts)
        if h.prompt:
            self.say(f"  {h.prompt}")
        if h.options:
            self.say("    options: " + " | ".join(h.options))
        self.in_intake = not h.done

    def prompt(self) -> str:
        return "intake> " if self.in_intake else f"{self.role}> "

    def handle(self, line: str) -> bool:
        """Handle one line. Returns False to quit."""
        line = line.strip()
        if not line:
            return True
        try:
            if self.in_intake:
                if line.lower() == "cancel":
                    self.show_hint(self.core.cancel_intake(self.crew_id))
                else:
                    self.show_hint(self.core.answer_intake(self.actor, line, crew_id=self.crew_id))
                return True
            cmd, *args = shlex.split(line)
            cmd = cmd.lower()
            if cmd in ("quit", "exit"):
                return False
            if cmd == "help":
                self.say(HELP.format(kinds=", ".join(self.core.profile.vitals), scenarios=", ".join(SCENARIOS)))
            elif cmd == "vitals":
                self.show(self.core.vitals(self.crew_id, self.actor))
            elif cmd == "vital":
                self.show(self.core.vital(args[0], self.crew_id, self.actor))
            elif cmd == "trend":
                self.show(self.core.trend(args[0], float(args[1]) if len(args) > 1 else 30, self.crew_id, self.actor))
            elif cmd == "advance":
                secs = parse_duration(args[0])
                self.core.clock.advance(secs)
                n = self.sim.run_until(self.core.clock.now())
                self.say(f"  +{args[0]}: {n} readings ({self.sim.scenario.name})")
                for ro in self.core.escalations(self.crew_id, self.actor, open_only=True):
                    self.say(f"  ! [VERIFIED {ro.provenance_id}] {ro.text}")
            elif cmd == "scenario":
                self.sim = Simulator(self.core, args[0], start=self.core.clock.now(), crew_id=self.crew_id)
                self.say(f"  scenario {args[0]}: {self.sim.scenario.description}")
            elif cmd == "symptom":
                self.show_hint(self.core.start_intake(self.crew_id))
            elif cmd == "symptoms":
                self.show(self.core.symptoms(self.crew_id, self.actor) or [])
                if not self.core.store.symptoms(self.crew_id):
                    self.say("  No symptoms on record.")
            elif cmd == "escalations":
                rows = self.core.escalations(self.crew_id, self.actor)
                self.show(rows) if rows else self.say("  No escalations.")
            elif cmd == "role":
                if args[0] not in ("crew", "cmo"):
                    raise ValueError("role is crew or cmo")
                self.role = args[0]
                self.say(f"  acting as {self.actor}")
            elif cmd == "ack":
                self.show(self.core.acknowledge(int(args[0]), self.actor, role=self.role))
            elif cmd == "summary":
                self.show(self.core.summary(self.crew_id, self.actor))
            elif cmd == "show":
                ro = self.core.store.readout(args[0])
                self.say(f"  {ro}" if ro else "  no such readout")
            elif cmd == "audit":
                for e in self.core.store.audit_log(int(args[0]) if args else 15):
                    self.say(f"  {e['ts']:.0f} {e['actor']:>6} {e['action']} {e['detail']}")
            else:
                self.say(f"  unknown command {cmd!r}; type help")
        except IntakeError as e:
            self.say(f"  not accepted ({e.code}): {e}")
        except PermissionError as e:
            self.say(f"  refused: {e}")
        except (KeyError, ValueError, IndexError) as e:
            self.say(f"  error: {e}")
        return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Choana mission core: crew-health text UI (simulated data)")
    ap.add_argument("--scenario", default="nominal", choices=list(SCENARIOS))
    ap.add_argument("--warmup", default="10m", help="simulated time to run before the prompt (default 10m)")
    ap.add_argument("--db", default=":memory:", help="SQLite file (default: in memory)")
    a = ap.parse_args(argv)

    clock = VirtualClock()
    core = HealthCore(Store(a.db), clock=clock)
    sim = Simulator(core, a.scenario, start=clock.now())
    ui = TextUI(core, sim)
    ui.say(f"Choana mission core · {core.profile.title} v{core.profile.version}")
    ui.say(f"{core.profile.disclaimer}")
    ui.say(f"Scenario {a.scenario}: {sim.scenario.description}")
    ui.handle(f"advance {a.warmup}")
    ui.say("Type help for commands.")
    while True:
        try:
            line = input(ui.prompt())
        except EOFError:
            break
        if not ui.handle(line):
            break
    return 0
