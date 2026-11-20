"""SQLite store for the mission core. Append-only, except an escalation's acknowledgement
and starting a new record (archive_and_clear, an operator action from the panel).

Health data is the most sensitive data Choana holds. The store is a local file (or memory)
and never leaves the machine. Encryption at rest and a retention policy are still open
(docs/health-module.md).
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS readings (
    id INTEGER PRIMARY KEY, ts REAL NOT NULL, crew_id TEXT NOT NULL, kind TEXT NOT NULL,
    value REAL NOT NULL, source TEXT NOT NULL, quality TEXT NOT NULL CHECK (quality IN ('valid', 'implausible'))
);
CREATE INDEX IF NOT EXISTS readings_by_kind ON readings (crew_id, kind, ts);
CREATE TABLE IF NOT EXISTS symptoms (
    id INTEGER PRIMARY KEY, ts REAL NOT NULL, crew_id TEXT NOT NULL, category TEXT NOT NULL,
    onset TEXT NOT NULL, severity INTEGER NOT NULL, notes TEXT NOT NULL, reported_by TEXT NOT NULL,
    red_flag INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS escalations (
    id INTEGER PRIMARY KEY, ts REAL NOT NULL, crew_id TEXT NOT NULL, cause TEXT NOT NULL,
    cause_key TEXT NOT NULL, reason TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('raised', 'acknowledged')),
    ack_by TEXT, ack_ts REAL
);
CREATE TABLE IF NOT EXISTS measurements (
    id INTEGER PRIMARY KEY, ts REAL NOT NULL, crew_id TEXT NOT NULL, device TEXT NOT NULL,
    requested_by TEXT NOT NULL, status TEXT NOT NULL CHECK (status IN ('pending', 'complete')),
    done_ts REAL
);
CREATE TABLE IF NOT EXISTS readouts (
    provenance_id TEXT PRIMARY KEY, ts REAL NOT NULL, template_id TEXT NOT NULL,
    profile_ref TEXT NOT NULL, text TEXT NOT NULL, data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY, ts REAL NOT NULL, actor TEXT NOT NULL, action TEXT NOT NULL, detail TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class Reading:
    id: int
    ts: float
    crew_id: str
    kind: str
    value: float
    source: str
    quality: str


@dataclass(frozen=True)
class Symptom:
    id: int
    ts: float
    crew_id: str
    category: str
    onset: str
    severity: int
    notes: str
    reported_by: str
    red_flag: bool


@dataclass(frozen=True)
class Escalation:
    id: int
    ts: float
    crew_id: str
    cause: str  # "vital" or "symptom"
    cause_key: str  # vital kind or symptom category
    reason: str
    status: str  # "raised" or "acknowledged"; never "delivered": there is no real recipient
    ack_by: str | None
    ack_ts: float | None


@dataclass(frozen=True)
class Measurement:
    """A request to an on-demand device, and whether its result has arrived."""

    id: int
    ts: float
    crew_id: str
    device: str
    requested_by: str
    status: str  # pending | complete
    done_ts: float | None


TABLES = ("readings", "symptoms", "escalations", "measurements", "readouts", "audit")


class Store:
    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.executescript(SCHEMA)

    # ---- starting a new record ---------------------------------------------------------
    def archive_and_clear(self, archive_path: str | Path | None) -> None:
        """Copy the whole record to `archive_path` (if given), then empty it. The only way rows
        leave the store: an operator's decision to start a new simulated record, with the old
        one kept as a file. Not reachable from any model-facing tool."""
        if archive_path is not None:
            dst = sqlite3.connect(str(archive_path))
            with dst:
                self.db.backup(dst)
            dst.close()
        with self.db:
            for t in TABLES:
                self.db.execute(f"DELETE FROM {t}")  # fixed table names

    # ---- writes ---------------------------------------------------------------------
    def add_reading(self, ts, crew_id, kind, value, source, quality) -> int:
        cur = self.db.execute(
            "INSERT INTO readings (ts, crew_id, kind, value, source, quality) VALUES (?, ?, ?, ?, ?, ?)",
            (ts, crew_id, kind, value, source, quality),
        )
        self.db.commit()
        return cur.lastrowid

    def add_symptom(self, ts, crew_id, category, onset, severity, notes, reported_by, red_flag) -> int:
        cur = self.db.execute(
            "INSERT INTO symptoms (ts, crew_id, category, onset, severity, notes, reported_by, red_flag)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (ts, crew_id, category, onset, severity, notes, reported_by, int(red_flag)),
        )
        self.db.commit()
        return cur.lastrowid

    def add_escalation(self, ts, crew_id, cause, cause_key, reason) -> int:
        cur = self.db.execute(
            "INSERT INTO escalations (ts, crew_id, cause, cause_key, reason, status) VALUES (?, ?, ?, ?, ?, 'raised')",
            (ts, crew_id, cause, cause_key, reason),
        )
        self.db.commit()
        return cur.lastrowid

    def acknowledge_escalation(self, esc_id: int, by: str, ts: float) -> None:
        self.db.execute(
            "UPDATE escalations SET status = 'acknowledged', ack_by = ?, ack_ts = ? WHERE id = ? AND status = 'raised'",
            (by, ts, esc_id),
        )
        self.db.commit()

    def add_measurement(self, ts, crew_id, device, requested_by) -> int:
        cur = self.db.execute(
            "INSERT INTO measurements (ts, crew_id, device, requested_by, status) VALUES (?, ?, ?, ?, 'pending')",
            (ts, crew_id, device, requested_by),
        )
        self.db.commit()
        return cur.lastrowid

    def complete_measurement(self, mid: int, ts: float) -> None:
        self.db.execute("UPDATE measurements SET status = 'complete', done_ts = ? WHERE id = ? AND status = 'pending'", (ts, mid))
        self.db.commit()

    def add_readout(self, provenance_id, ts, template_id, profile_ref, text, data: dict) -> None:
        self.db.execute(
            "INSERT INTO readouts (provenance_id, ts, template_id, profile_ref, text, data) VALUES (?, ?, ?, ?, ?, ?)",
            (provenance_id, ts, template_id, profile_ref, text, json.dumps(data, sort_keys=True)),
        )
        self.db.commit()

    def audit(self, ts: float, actor: str, action: str, **detail: Any) -> None:
        self.db.execute(
            "INSERT INTO audit (ts, actor, action, detail) VALUES (?, ?, ?, ?)",
            (ts, actor, action, json.dumps(detail, sort_keys=True, default=str)),
        )
        self.db.commit()

    # ---- reads ----------------------------------------------------------------------
    def latest(self, crew_id: str, kind: str, quality: str | None = None) -> Reading | None:
        q = "SELECT * FROM readings WHERE crew_id = ? AND kind = ?"
        args: list = [crew_id, kind]
        if quality:
            q += " AND quality = ?"
            args.append(quality)
        row = self.db.execute(q + " ORDER BY ts DESC, id DESC LIMIT 1", args).fetchone()
        return Reading(*row) if row else None

    def readings_since(self, crew_id: str, kind: str, since: float, quality: str = "valid") -> list[Reading]:
        rows = self.db.execute(
            "SELECT * FROM readings WHERE crew_id = ? AND kind = ? AND ts >= ? AND quality = ? ORDER BY ts, id",
            (crew_id, kind, since, quality),
        ).fetchall()
        return [Reading(*r) for r in rows]

    def history(self, crew_id: str, kind: str, since: float, limit: int = 2000) -> list[Reading]:
        """Every reading of one vital since a time, valid and implausible, oldest first."""
        rows = self.db.execute(
            "SELECT * FROM (SELECT * FROM readings WHERE crew_id = ? AND kind = ? AND ts >= ?"
            " ORDER BY ts DESC, id DESC LIMIT ?) ORDER BY ts, id",
            (crew_id, kind, since, limit),
        ).fetchall()
        return [Reading(*r) for r in rows]

    def measurements(self, crew_id: str | None = None, status: str | None = None, limit: int = 50) -> list[Measurement]:
        q, args = "SELECT * FROM measurements WHERE 1=1", []
        if crew_id:
            q += " AND crew_id = ?"
            args.append(crew_id)
        if status:
            q += " AND status = ?"
            args.append(status)
        rows = self.db.execute(q + " ORDER BY id DESC LIMIT ?", [*args, limit]).fetchall()
        return [Measurement(*r) for r in reversed(rows)]

    def symptoms(self, crew_id: str) -> list[Symptom]:
        rows = self.db.execute("SELECT * FROM symptoms WHERE crew_id = ? ORDER BY ts, id", (crew_id,)).fetchall()
        return [Symptom(*r[:-1], red_flag=bool(r[-1])) for r in rows]

    def escalations(self, crew_id: str | None = None, status: str | None = None) -> list[Escalation]:
        q, args = "SELECT * FROM escalations WHERE 1=1", []
        if crew_id:
            q += " AND crew_id = ?"
            args.append(crew_id)
        if status:
            q += " AND status = ?"
            args.append(status)
        return [Escalation(*r) for r in self.db.execute(q + " ORDER BY ts, id", args).fetchall()]

    def open_escalation(self, crew_id: str, cause: str, cause_key: str) -> Escalation | None:
        row = self.db.execute(
            "SELECT * FROM escalations WHERE crew_id = ? AND cause = ? AND cause_key = ? AND status = 'raised'"
            " ORDER BY ts DESC LIMIT 1",
            (crew_id, cause, cause_key),
        ).fetchone()
        return Escalation(*row) if row else None

    def readout(self, provenance_id: str) -> dict | None:
        row = self.db.execute("SELECT * FROM readouts WHERE provenance_id = ?", (provenance_id,)).fetchone()
        if not row:
            return None
        pid, ts, tid, pref, text, data = row
        return {"provenance_id": pid, "ts": ts, "template_id": tid, "profile_ref": pref, "text": text, "data": json.loads(data)}

    def audit_log(self, limit: int = 50) -> list[dict]:
        rows = self.db.execute("SELECT ts, actor, action, detail FROM audit ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [{"ts": ts, "actor": a, "action": act, "detail": json.loads(d)} for ts, a, act, d in reversed(rows)]
