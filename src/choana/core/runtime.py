"""One live mission core for a process: the core, a real-time simulator, and a shared lock.

The gateway holds one HealthRuntime, so every voice session and the web panel see the same
crew-health data. The simulator runs in real time; switching scenario can start it part way
through (`stage` or `elapsed_min`). On an empty record that much history is back-filled, so
trends have data; on an existing record the scenario jumps ahead without writing history.
"""

from __future__ import annotations

import asyncio
import threading

from choana.core.clock import SystemClock
from choana.core.health import HealthCore
from choana.core.simulator import SCENARIOS, Simulator
from choana.core.store import Store
from choana.core.tools import HealthTools


class HealthRuntime:
    def __init__(self, scenario: str = "nominal", elapsed_min: float = 10, db: str = ":memory:", operator: str = "CM-1"):
        self.core = HealthCore(Store(db), clock=SystemClock())
        self.operator = operator
        self.lock = threading.RLock()
        self.sim: Simulator
        self.scenario = scenario
        self.set_scenario(scenario, elapsed_min)
        self._task: asyncio.Task | None = None

    def set_scenario(self, scenario: str, elapsed_min: float | None = None, stage: str | None = None) -> dict:
        """Switch scenario, starting at `stage` (beginning | developing | full) or `elapsed_min`."""
        if scenario not in SCENARIOS:
            raise KeyError(f"unknown scenario {scenario!r}; known: {', '.join(SCENARIOS)}")
        if stage is not None:
            elapsed_min = SCENARIOS[scenario].stage_minutes(stage)
        elapsed_min = float(elapsed_min or 0)
        with self.lock:
            now = self.core.clock.now()
            if self.core.store.latest(self.operator, "heart_rate") is None:
                # Empty record (startup): back-fill the elapsed minutes so trends have history.
                self.sim = Simulator(
                    self.core, scenario, start=now - float(elapsed_min) * 60, crew_id=self.operator, baseline=True
                )
            else:
                # Existing data: jump to that point of the scenario now. Back-filling would write a
                # second history over minutes that already have readings (lab F28).
                self.sim = Simulator(self.core, scenario, start=now, crew_id=self.operator, offset_min=elapsed_min)
            self.sim.run_until(now)
            self.scenario = scenario
            self.stage = stage or f"{elapsed_min:g} min in"
            self.core.store.audit(now, "operator-ui", "scenario_set", scenario=scenario, elapsed_min=elapsed_min, stage=stage)
        return {"scenario": scenario, "stage": self.stage, "description": SCENARIOS[scenario].description}

    def request_measurement(self, kind: str, actor: str = "operator-ui") -> dict:
        """A measurement asked for from the panel. The result arrives like any other."""
        with self.lock:
            self.sim.run_until(self.core.clock.now())
            ro, mid = self.core.request_measurement(kind, actor, crew_id=self.operator)
        return {"measurement_id": mid, "readout": ro.to_dict()}

    def history(self, kind: str, minutes: float = 60) -> dict:
        with self.lock:
            self.sim.run_until(self.core.clock.now())
            return self.core.history(kind, minutes, self.operator)

    def tools(self) -> HealthTools:
        """Tools bound to the crew member, sharing this runtime's lock and simulator."""
        return _RuntimeTools(self)

    def snapshot(self) -> dict:
        with self.lock:
            self.sim.run_until(self.core.clock.now())
            snap = self.core.snapshot(self.operator)
        snap["scenario"] = {"name": self.scenario, "stage": self.stage, "description": SCENARIOS[self.scenario].description}
        snap["scenarios"] = {n: s.description for n, s in SCENARIOS.items()}
        return snap

    def start(self, interval: float = 1.0) -> None:
        async def tick():
            while True:
                with self.lock:
                    self.sim.run_until(self.core.clock.now())
                await asyncio.sleep(interval)

        self._task = asyncio.create_task(tick())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()


class _RuntimeTools(HealthTools):
    """HealthTools that always use the runtime's current simulator (scenarios can change)."""

    def __init__(self, rt: HealthRuntime):
        super().__init__(rt.core, rt.operator, sim=None, lock=rt.lock)
        self._rt = rt

    def sync(self) -> None:
        with self.lock:
            self._rt.sim.run_until(self.core.clock.now())
