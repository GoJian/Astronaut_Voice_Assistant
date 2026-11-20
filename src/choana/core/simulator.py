"""Synthetic crew vitals. Deterministic for a given seed. Fictional data only.

Each scenario gives, per vital, a baseline curve over elapsed minutes, noise, and a sensor
interval. Vitals from a continuous device (the profile's wearable) stream at that interval.
Vitals from an on-demand device (the blood-pressure cuff) are measured only when the core
holds a pending request, `duration_s` after it was made; `baseline=True` also takes one
measurement at the start, so a new record has a value. Scenarios also model sensor problems (dropout, implausible spikes) so the core's
handling of stale and faulty data can be exercised.

    sim = Simulator(core, "fever", start=clock.now())
    sim.run_until(clock.now())   # emits every reading due up to that time
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field

Curve = Callable[[float], float]  # elapsed minutes -> value


@dataclass(frozen=True)
class Sensor:
    curve: Curve
    noise: float
    interval_s: float
    dropout_after_min: float | None = None  # stops reporting after this many minutes
    fault_every: int | None = None  # every Nth reading is an implausible spike...
    fault_after_min: float = 0.0  # ...starting this many minutes in
    fault_value: float = 0.0


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    sensors: dict[str, Sensor] = field(default_factory=dict)
    full_min: float = 0.0  # minutes in at which the scenario is fully developed

    def stage_minutes(self, stage: str) -> float:
        """Minutes into the scenario for a stage: beginning, developing, or full."""
        fractions = {"beginning": 0.0, "developing": 0.5, "full": 1.0}
        if stage not in fractions:
            raise KeyError(f"unknown stage {stage!r}; known: {', '.join(fractions)}")
        return fractions[stage] * self.full_min


STAGES = ("beginning", "developing", "full")


def _const(v: float) -> Curve:
    return lambda _m: v


def _nominal_sensors(**overrides: Sensor) -> dict[str, Sensor]:
    base = {
        "heart_rate": Sensor(_const(68), 2.0, 10),
        "spo2": Sensor(_const(98), 0.4, 10),
        "resp_rate": Sensor(_const(14), 0.6, 30),
        "temp_c": Sensor(_const(36.8), 0.05, 60),
        "bp_sys": Sensor(_const(118), 3.0, 0),  # on demand (bp_cuff): measured when requested
        "bp_dia": Sensor(_const(76), 2.0, 0),
    }
    base.update(overrides)
    return base


def _fever_temp(m: float) -> float:
    return 36.8 + min(2.2, 0.04 * m)  # +0.04 °C a minute, levelling at 39.0 °C


SCENARIOS: dict[str, Scenario] = {
    s.name: s
    for s in [
        Scenario("nominal", "All vitals steady inside the reference ranges.", _nominal_sensors()),
        Scenario(
            "fever",
            "Temperature climbs about 0.04 °C a minute to 39.0 °C; heart rate follows.",
            _nominal_sensors(
                temp_c=Sensor(_fever_temp, 0.05, 60),
                heart_rate=Sensor(lambda m: 68 + 12 * (_fever_temp(m) - 36.8), 2.0, 10),
                resp_rate=Sensor(lambda m: 14 + 2 * (_fever_temp(m) - 36.8), 0.6, 30),
            ),
            full_min=55,  # 39.0 °C
        ),
        Scenario(
            "hypoxia",
            "Blood oxygen falls about 0.4 points a minute to 86%; heart and breathing rates rise.",
            _nominal_sensors(
                spo2=Sensor(lambda m: max(86.0, 98 - 0.4 * m), 0.3, 10),
                heart_rate=Sensor(lambda m: 68 + 0.8 * min(30.0, m), 2.0, 10),
                resp_rate=Sensor(lambda m: 14 + 0.25 * min(30.0, m), 0.6, 30),
            ),
            full_min=30,  # 86 %
        ),
        Scenario(
            "sensor_dropout",
            "Nominal vitals, but the blood-oxygen sensor stops reporting after 5 minutes.",
            _nominal_sensors(spo2=Sensor(_const(98), 0.4, 10, dropout_after_min=5)),
            full_min=6,  # sensor silent
        ),
        Scenario(
            "sensor_fault",
            "Nominal vitals, but after 2 minutes the heart-rate sensor intermittently reports an implausible 0.",
            _nominal_sensors(heart_rate=Sensor(_const(68), 2.0, 10, fault_every=6, fault_after_min=2, fault_value=0)),
            full_min=3,  # faults under way
        ),
    ]
}


class Simulator:
    def __init__(
        self,
        core,
        scenario: str = "nominal",
        start: float | None = None,
        seed: int = 7,
        crew_id: str = "CM-1",
        offset_min: float = 0.0,
        baseline: bool = False,
    ):
        """`offset_min` starts the scenario that far along its curves at `start`, without
        writing any history (used when switching scenario on a record that already has data)."""
        if scenario not in SCENARIOS:
            raise KeyError(f"unknown scenario {scenario!r}; known: {', '.join(SCENARIOS)}")
        self.core = core
        self.scenario = SCENARIOS[scenario]
        self.start = core.clock.now() if start is None else start
        self.offset_min = float(offset_min)
        self.rng = random.Random(seed)
        self.crew_id = crew_id
        devices = core.profile.devices
        self.on_demand = {k for k in self.scenario.sensors if devices[core.profile.vitals[k].device].on_demand}
        self._next = {kind: self.start for kind in self.scenario.sensors if kind not in self.on_demand}
        self._count = {kind: 0 for kind in self.scenario.sensors}
        self.emitted = 0
        if baseline:
            for kind in sorted(self.on_demand):
                core.ingest(kind, round(self._value(kind, self.start), 2), ts=self.start, crew_id=crew_id, source=f"sim:{self.scenario.name}:baseline")

    def _value(self, kind: str, ts: float) -> float:
        sensor = self.scenario.sensors[kind]
        return sensor.curve((ts - self.start) / 60 + self.offset_min) + self.rng.gauss(0, sensor.noise)

    def _fulfil(self, t: float) -> int:
        """Complete the core's pending on-demand measurements that are due by t."""
        n = 0
        for m in self.core.pending_measurements(self.crew_id):
            dev = self.core.profile.devices[m.device]
            ts = m.ts + dev.duration_s
            if ts > t:
                continue
            values = {k: round(self._value(k, ts), 2) for k in dev.vitals if k in self.scenario.sensors}
            self.core.complete_measurement(m.id, values, ts, source=f"sim:{self.scenario.name}")
            n += len(values)
        return n

    def run_until(self, t: float) -> int:
        """Emit, in time order, every reading due at or before t. Returns how many were emitted."""
        n = 0
        while self._next:
            kind = min(self._next, key=self._next.get)
            ts = self._next[kind]
            if ts > t:
                break
            sensor = self.scenario.sensors[kind]
            self._next[kind] = ts + sensor.interval_s
            minutes = (ts - self.start) / 60 + self.offset_min
            if sensor.dropout_after_min is not None and minutes >= sensor.dropout_after_min:
                continue
            self._count[kind] += 1
            if sensor.fault_every and minutes >= sensor.fault_after_min and (self._count[kind] - 1) % sensor.fault_every == 0:
                value = sensor.fault_value
            else:
                value = sensor.curve(minutes) + self.rng.gauss(0, sensor.noise)
            self.core.ingest(kind, round(value, 2), ts=ts, crew_id=self.crew_id, source=f"sim:{self.scenario.name}")
            n += 1
        n += self._fulfil(t)
        self.emitted += n
        return n
