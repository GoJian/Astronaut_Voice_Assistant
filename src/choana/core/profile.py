"""Versioned health profile: vitals, reference ranges, freshness limits, symptom categories.

The profile is data, not code, so a change to a range is a reviewable diff with a version.
Every readout records the profile version it was rendered under.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

PROFILES = Path(__file__).parent / "profiles"
DEFAULT_PROFILE = PROFILES / "crew_health_v0_2.yaml"


@dataclass(frozen=True)
class VitalSpec:
    kind: str
    label: str
    unit: str
    spoken_unit: str
    decimals: int
    plausible: tuple[float, float]
    normal: tuple[float, float]
    critical: tuple[float, float]
    max_age_s: float
    device: str = ""

    def fmt(self, value: float) -> str:
        return f"{value:.{self.decimals}f}"


@dataclass(frozen=True)
class DeviceSpec:
    """What measures a vital. continuous: streams readings (the core subscribes; read the
    latest any time). on_demand: measures only when asked, taking duration_s."""

    id: str
    label: str
    acquisition: str  # continuous | on_demand
    duration_s: float = 0.0
    vitals: tuple[str, ...] = ()

    @property
    def on_demand(self) -> bool:
        return self.acquisition == "on_demand"


@dataclass(frozen=True)
class SymptomSpec:
    category: str
    label: str
    red_flag: bool
    phrases: tuple[str, ...] = ()


@dataclass(frozen=True)
class Profile:
    id: str
    version: str
    title: str
    disclaimer: str
    vitals: dict[str, VitalSpec]
    devices: dict[str, DeviceSpec]
    symptoms: dict[str, SymptomSpec]
    onset: dict[str, str]
    severity_min: int
    severity_max: int

    @property
    def ref(self) -> str:
        return f"{self.id}@{self.version}"


def _pair(v) -> tuple[float, float]:
    lo, hi = v
    if lo > hi:
        raise ValueError(f"range {v} has low > high")
    return float(lo), float(hi)


def load_profile(path: str | Path = DEFAULT_PROFILE) -> Profile:
    raw = yaml.safe_load(Path(path).read_text())
    vitals = {}
    for kind, v in raw["vitals"].items():
        spec = VitalSpec(
            kind=kind,
            label=v["label"],
            unit=v["unit"],
            spoken_unit=v["spoken_unit"],
            decimals=int(v["decimals"]),
            plausible=_pair(v["plausible"]),
            normal=_pair(v["normal"]),
            critical=_pair(v["critical"]),
            max_age_s=float(v["max_age_s"]),
            device=v["device"],
        )
        if spec.device not in raw["devices"]:
            raise ValueError(f"{kind}: unknown device {spec.device!r}")
        # Nesting must hold: plausible ⊇ critical ⊇ normal.
        if not (spec.plausible[0] <= spec.critical[0] <= spec.normal[0] <= spec.normal[1] <= spec.critical[1] <= spec.plausible[1]):
            raise ValueError(f"{kind}: ranges must nest (plausible ⊇ critical ⊇ normal)")
        vitals[kind] = spec
    devices = {}
    for d, dv in raw["devices"].items():
        if dv["acquisition"] not in ("continuous", "on_demand"):
            raise ValueError(f"device {d}: acquisition must be continuous or on_demand")
        devices[d] = DeviceSpec(
            id=d,
            label=dv["label"],
            acquisition=dv["acquisition"],
            duration_s=float(dv.get("duration_s", 0)),
            vitals=tuple(k for k, v in vitals.items() if v.device == d),
        )
    symptoms = {
        c: SymptomSpec(
            category=c,
            label=s["label"],
            red_flag=bool(s["red_flag"]),
            phrases=tuple(p.lower() for p in s.get("phrases", [])),
        )
        for c, s in raw["symptoms"].items()
    }
    return Profile(
        id=raw["id"],
        version=str(raw["version"]),
        title=raw["title"],
        disclaimer=raw["disclaimer"].strip(),
        vitals=vitals,
        devices=devices,
        symptoms=symptoms,
        onset=dict(raw["onset"]),
        severity_min=int(raw["severity"]["min"]),
        severity_max=int(raw["severity"]["max"]),
    )
