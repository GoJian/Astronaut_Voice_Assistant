"""Regression tests for the crew-health module of the mission core (L0).

They pin the safety properties: stale or faulty data is never presented as current, every
number spoken comes from the core's typed values, nothing is logged without the owner's
confirmation, red flags escalate at once, and only the crew medical officer can acknowledge.
"""

from __future__ import annotations

import asyncio
import json
import re

import pytest

from choana.core.clock import VirtualClock
from choana.core.health import HealthCore
from choana.core.intake import IntakeError
from choana.core.profile import load_profile
from choana.core.readouts import VerifiedUtterance
from choana.core.simulator import SCENARIOS, Simulator

T0 = 1_800_000_000.0


@pytest.fixture
def core():
    return HealthCore(clock=VirtualClock(T0), crew={"CM-1": "Crew member 1 (fictional)", "CM-2": "Crew member 2 (fictional)"})


def numbers(text: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)?", text)


def assert_grounded(ro: VerifiedUtterance) -> None:
    """Every number in a readout's text appears in its typed values."""
    pool = " ".join(ro.values.values())
    for n in numbers(ro.text):
        assert n in numbers(pool), f"{n!r} in {ro.text!r} is not in values {ro.values}"


# ---- profile --------------------------------------------------------------------------


def test_profile_loads_and_is_versioned():
    p = load_profile()
    assert p.ref == "crew-health@0.3"
    assert {"heart_rate", "spo2", "temp_c"} <= set(p.vitals)
    assert any(s.red_flag for s in p.symptoms.values())


def test_profile_rejects_ranges_that_do_not_nest(tmp_path):
    raw = (load_profile.__globals__["DEFAULT_PROFILE"]).read_text()
    bad = raw.replace("normal: [50, 100]", "normal: [30, 100]")  # below the critical low of 40
    f = tmp_path / "bad.yaml"
    f.write_text(bad)
    with pytest.raises(ValueError, match="nest"):
        load_profile(f)


# ---- freshness ------------------------------------------------------------------------


def test_fresh_reading_is_current(core):
    core.ingest("heart_rate", 72)
    core.clock.advance(40)
    ro = core.vital("heart_rate")
    assert ro.template_id == "vital.current"
    assert "72" in ro.text and "40 seconds ago" in ro.text
    assert core.status("heart_rate") == "normal"


def test_stale_reading_is_never_presented_as_current(core):
    core.ingest("spo2", 97)
    core.clock.advance(121)  # max_age 120 s
    ro = core.vital("spo2")
    assert ro.template_id == "vital.stale"
    assert ro.text.startswith("No current blood oxygen saturation reading.")
    assert "older than the 2 minutes limit" in ro.text
    assert core.status("spo2") == "stale"


def test_missing_vital(core):
    ro = core.vital("bp_sys")
    assert ro.template_id == "vital.missing"
    assert numbers(ro.text) == []


def test_future_timestamp_rejected(core):
    with pytest.raises(ValueError, match="future"):
        core.ingest("heart_rate", 70, ts=T0 + 60)
    assert core.store.latest("CM-1", "heart_rate") is None


# ---- ranges and sensor faults -----------------------------------------------------------


@pytest.mark.parametrize(("value", "phrase"), [(45, "Below the reference range"), (110, "Above the reference range")])
def test_out_of_range_is_stated(core, value, phrase):
    core.ingest("heart_rate", value)
    ro = core.vital("heart_rate")
    assert phrase in ro.text
    assert_grounded(ro)


def test_implausible_value_is_never_spoken(core):
    core.ingest("heart_rate", 71)
    core.clock.advance(10)
    core.ingest("heart_rate", 0)  # below plausible 20: a sensor fault
    ro = core.vital("heart_rate")
    assert ro.template_id == "vital.current+fault"
    assert "rejected as a sensor fault" in ro.text
    assert "71" in ro.text and " 0 " not in f" {ro.text} "
    assert core.status("heart_rate") == "fault"


def test_value_is_rounded_before_range_checks(core):
    # 89.6 % would be spoken as "90"; it must not then be called "below the limit of 90".
    core.ingest("spo2", 89.6)
    ro = core.vital("spo2")
    assert "90 percent" in ro.text
    assert core.store.escalations("CM-1") == []


def test_spoken_value_never_contradicts_its_range_phrase(core):
    spec = core.profile.vitals["resp_rate"]
    for raw in (20.3, 20.6, 11.6, 11.4):
        core.ingest("resp_rate", raw)
        ro = core.vital("resp_rate")
        spoken = float(ro.values["value"])
        lo, hi = spec.normal
        expected = "Within" if lo <= spoken <= hi else ("Above" if spoken > hi else "Below")
        assert expected in ro.text, ro.text
        core.clock.advance(1)


# ---- escalations ------------------------------------------------------------------------


def test_critical_vital_escalates_once_per_episode(core):
    for v in (89, 88, 87):
        core.ingest("spo2", v)
        core.clock.advance(10)
    escs = core.store.escalations("CM-1")
    assert len(escs) == 1 and escs[0].status == "raised"
    core.acknowledge(escs[0].id, "cmo", role="cmo")
    core.ingest("spo2", 86)  # still the same episode: no new escalation
    assert len(core.store.escalations("CM-1")) == 1
    core.ingest("spo2", 96)  # recovered...
    core.clock.advance(10)
    core.ingest("spo2", 88)  # ...then a new episode
    assert len(core.store.escalations("CM-1")) == 2


def test_escalation_status_is_never_delivered(core):
    core.ingest("heart_rate", 140)
    (ro,) = core.escalations()
    assert "Not yet acknowledged." in ro.text
    assert "deliver" not in ro.text.lower() and "sent" not in ro.text.lower()


def test_only_cmo_can_acknowledge(core):
    core.ingest("heart_rate", 140)
    esc = core.store.escalations("CM-1")[0]
    with pytest.raises(PermissionError):
        core.acknowledge(esc.id, "CM-1", role="crew")
    assert core.store.escalations("CM-1")[0].status == "raised"
    assert any(e["action"] == "ack_rejected" for e in core.store.audit_log())
    ro = core.acknowledge(esc.id, "cmo", role="cmo")
    assert ro.text.endswith("Acknowledged.")


# ---- symptom intake -------------------------------------------------------------------


def run_intake(core, answers, operator="CM-1"):
    core.start_intake(operator)
    hint = None
    for a in answers:
        hint = core.answer_intake(operator, a)
    return hint


def test_intake_logs_only_after_confirmation(core):
    hint = run_intake(core, ["stomach upset", "within_hour", "4", "after lunch"])
    assert hint.step == "confirm"
    assert hint.readouts[0].template_id == "symptom.confirm"
    assert core.store.symptoms("CM-1") == []  # not logged yet
    done = core.answer_intake("CM-1", "yes")
    assert done.done and done.step == "logged"
    (s,) = core.store.symptoms("CM-1")
    assert (s.category, s.onset, s.severity, s.notes) == ("stomach_upset", "within_hour", 4, "after lunch")


def test_intake_no_at_confirm_logs_nothing(core):
    run_intake(core, ["headache", "hours", "3", "none", "no"])
    assert core.store.symptoms("CM-1") == []


def test_answer_is_validated_for_the_current_step_only(core):
    core.start_intake("CM-1")
    core.answer_intake("CM-1", "headache")
    # "yes" at the onset step is not a confirmation, and cannot skip ahead.
    with pytest.raises(IntakeError) as e:
        core.answer_intake("CM-1", "yes")
    assert e.value.code == "invalid_value"
    assert core.intake_status("CM-1")["step"] == "onset"


@pytest.mark.parametrize("bad", ["11", "-1", "4.5", "four or five", "bad"])
def test_severity_out_of_scale_rejected(core, bad):
    run_intake(core, ["headache", "hours"])
    with pytest.raises(IntakeError):
        core.answer_intake("CM-1", bad)


def test_only_the_owner_can_answer_or_confirm(core):
    run_intake(core, ["headache", "hours", "3", "none"])
    with pytest.raises(IntakeError) as e:
        core.answer_intake("CM-2", "yes", crew_id="CM-1")
    assert e.value.code == "not_owner"
    assert core.store.symptoms("CM-1") == []
    assert core.intake_status("CM-1")["step"] == "confirm"


def test_unknown_operator_cannot_start(core):
    with pytest.raises(PermissionError):
        core.start_intake("intruder")


def test_a_new_intake_sets_the_open_one_aside(core):
    core.start_intake("CM-1", ["sleep_problem"])
    h = core.start_intake("CM-1")  # a new symptom: the open entry is set aside, not logged
    assert h.preface == "The unfinished entry for trouble sleeping was set aside and not logged."
    assert h.step == "category" and not core.store.symptoms("CM-1")


def test_answer_without_intake(core):
    with pytest.raises(IntakeError) as e:
        core.answer_intake("CM-1", "headache")
    assert e.value.code == "no_intake"


def test_red_flag_escalates_at_the_category_step(core):
    core.start_intake("CM-1")
    hint = core.answer_intake("CM-1", "chest pain")
    assert hint.step == "onset"  # the intake continues...
    assert hint.readouts and hint.readouts[0].template_id == "escalation.status"  # ...but escalation is immediate
    (esc,) = core.store.escalations("CM-1")
    assert esc.cause == "symptom" and esc.cause_key == "chest_pain" and esc.status == "raised"


def test_red_flag_escalation_survives_cancel(core):
    core.start_intake("CM-1")
    core.answer_intake("CM-1", "difficulty breathing")
    core.cancel_intake("CM-1")
    assert len(core.store.escalations("CM-1", "raised")) == 1


# ---- readouts, provenance, audit ------------------------------------------------------------


def test_every_readout_is_grounded_and_stored(core):
    sim = Simulator(core, "fever", start=T0)
    core.clock.advance(45 * 60)
    sim.run_until(core.clock.now())
    run_intake(core, ["dizziness", "just_now", "2", "felt it after 3 laps", "yes"])
    out = [*core.vitals(), core.trend("temp_c", 30), *core.symptoms(), *core.escalations(), core.summary()]
    for ro in out:
        assert_grounded(ro)
        stored = core.store.readout(ro.provenance_id)
        assert stored and stored["text"] == ro.text and stored["profile_ref"] == "crew-health@0.3"
    logged = {e["detail"].get("provenance_id") for e in core.store.audit_log(10_000) if e["action"] == "readout"}
    assert {ro.provenance_id for ro in out} <= logged


def test_summary_states_it_is_not_a_diagnosis(core):
    ro = core.summary()
    assert "Not a diagnosis" in ro.text
    assert "No symptoms logged." in ro.text and "No escalations." in ro.text


# ---- simulator ------------------------------------------------------------------------


def test_scenarios_are_deterministic():
    def run():
        c = HealthCore(clock=VirtualClock(T0))
        s = Simulator(c, "fever", start=T0, seed=3)
        c.clock.advance(600)
        s.run_until(c.clock.now())
        return [(r.kind, r.value) for r in c.store.readings_since("CM-1", "heart_rate", 0)]

    assert run() == run()


@pytest.mark.parametrize(
    ("scenario", "minutes", "kind", "status"),
    [
        ("nominal", 30, "heart_rate", "normal"),
        ("fever", 40, "temp_c", "high"),
        ("hypoxia", 25, "spo2", "low"),
        ("sensor_dropout", 10, "spo2", "stale"),
    ],
)
def test_scenarios_produce_expected_status(scenario, minutes, kind, status):
    c = HealthCore(clock=VirtualClock(T0))
    s = Simulator(c, scenario, start=T0)
    c.clock.advance(minutes * 60)
    s.run_until(c.clock.now())
    assert c.status(kind) == status


def test_hypoxia_scenario_escalates():
    c = HealthCore(clock=VirtualClock(T0))
    s = Simulator(c, "hypoxia", start=T0)
    c.clock.advance(30 * 60)
    s.run_until(c.clock.now())
    escs = c.store.escalations("CM-1")
    assert [e.cause_key for e in escs] == ["spo2"]


def test_sensor_fault_scenario_flags_but_never_reports_zero():
    c = HealthCore(clock=VirtualClock(T0))
    s = Simulator(c, "sensor_fault", start=T0)
    seen_fault = False
    for _ in range(60):
        c.clock.advance(10)
        s.run_until(c.clock.now())
        ro = c.vital("heart_rate")
        seen_fault |= ro.template_id.endswith("+fault")
        assert "heart rate 0 " not in ro.text.lower()
    assert seen_fault
    assert SCENARIOS["sensor_fault"].sensors["heart_rate"].fault_value == 0


# ---- MCP tool surface -----------------------------------------------------------------


def call(server, name, args=None):
    result = asyncio.run(server.call_tool(name, args or {}))
    assert not result.is_error
    return json.loads(result.content[0].text)


def test_mcp_tools_and_privileges():
    from choana.core.mcp_server import build_server

    c = HealthCore(clock=VirtualClock(T0))
    server = build_server(c, "CM-1", Simulator(c, "nominal", start=T0))
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert {"get_vitals", "get_vital", "get_trend", "start_symptom_intake", "answer_symptom_intake"} <= names
    # No model-facing tool can acknowledge, edit, delete, or set an identity.
    assert not any(w in n for n in names for w in ("ack", "delete", "edit", "set_", "update"))
    for t in asyncio.run(server.list_tools()):
        props = (t.input_schema or {}).get("properties", {})
        assert not {"operator", "crew_id", "actor", "role"} & set(props), t.name


def test_mcp_readouts_and_errors():
    from choana.core.mcp_server import build_server

    c = HealthCore(clock=VirtualClock(T0))
    server = build_server(c, "CM-1", Simulator(c, "nominal", start=T0))
    c.clock.advance(120)
    ro = call(server, "get_vital", {"kind": "heart_rate"})
    assert ro["kind"] == "verified_utterance" and c.store.readout(ro["provenance_id"])
    err = call(server, "get_vital", {"kind": "nope"})
    assert err["kind"] == "error" and err["code"] == "invalid_argument"
    assert call(server, "answer_symptom_intake", {"answer": "yes"})["code"] == "no_intake"
    h = call(server, "start_symptom_intake")
    assert h["kind"] == "hint" and h["step"] == "category"
    for a in ["headache", "hours", "2", "none"]:
        h = call(server, "answer_symptom_intake", {"answer": a})
    assert h["step"] == "confirm" and h["readouts"][0]["kind"] == "verified_utterance"
    assert call(server, "answer_symptom_intake", {"answer": "yes"})["step"] == "logged"


# ---- text UI --------------------------------------------------------------------------


def test_text_ui_runs_without_network_or_llm(monkeypatch):
    import io
    import socket

    from choana.core.cli import TextUI

    def no_network(*a, **k):
        raise AssertionError("the text UI must not open network connections")

    monkeypatch.setattr(socket, "socket", no_network)
    c = HealthCore(clock=VirtualClock(T0))
    out = io.StringIO()
    ui = TextUI(c, Simulator(c, "hypoxia", start=T0), out=out)
    for line in ["advance 30m", "vital spo2", "symptom", "headache", "hours", "3", "none", "yes", "ack 1", "role cmo", "ack 1", "summary"]:
        assert ui.handle(line)
    text = out.getvalue()
    assert "#1 Escalated to the crew medical officer" in text and "Not yet acknowledged" in text
    assert "refused: only the crew medical officer" in text
    assert "Acknowledged." in text and "Logged: headache" in text



@pytest.mark.parametrize(
    ("said", "key"),
    [
        ("a few minutes ago", "just_now"),
        ("just now", "just_now"),
        ("maybe an hour ago", "within_hour"),
        ("about half an hour ago", "within_hour"),
        ("three hours ago", "hours"),
        ("since yesterday", "days"),
        ("this morning", "hours"),
    ],
)
def test_onset_from_everyday_words(core, said, key):
    core.start_intake("CM-1")
    core.answer_intake("CM-1", "headache")
    core.answer_intake("CM-1", said)
    assert core._intakes["CM-1"].answers["onset"] == key


def test_unclear_onset_is_refused(core):
    core.start_intake("CM-1")
    core.answer_intake("CM-1", "headache")
    with pytest.raises(IntakeError):
        core.answer_intake("CM-1", "a while")



@pytest.mark.parametrize(("said", "n"), [("4", 4), ("about a four", 4), ("maybe a 6", 6), ("ten", 10)])
def test_severity_from_everyday_words(core, said, n):
    run_intake(core, ["headache", "hours", said])
    assert core._intakes["CM-1"].answers["severity"] == n


@pytest.mark.parametrize(("said", "ok"), [("yes, that's right", True), ("yeah", True), ("no, that's wrong", False), ("not right", False)])
def test_confirm_from_everyday_words(core, said, ok):
    done = run_intake(core, ["headache", "hours", "3", "none", said])
    assert (done.step == "logged") is ok



# ---- overview and scenario switching ------------------------------------------------------------


def test_overview_all_normal(core):
    for kind, v in [("heart_rate", 70), ("spo2", 98), ("resp_rate", 14), ("temp_c", 36.8), ("bp_sys", 118), ("bp_dia", 76)]:
        core.ingest(kind, v)
    ro = core.vitals_overview()
    assert ro.text == (
        "All vitals are current and within their reference ranges. Heart rate, blood oxygen saturation, "
        "respiratory rate, body temperature and blood pressure measured in the last minute."
    )
    assert_grounded(ro)


def test_overview_says_when_each_in_range_vital_was_measured(core):
    core.ingest("bp_sys", 118)
    core.ingest("bp_dia", 76)
    core.clock.advance(20 * 60)
    for kind, v in [("heart_rate", 70), ("spo2", 98), ("resp_rate", 14), ("temp_c", 39.0)]:
        core.ingest(kind, v)
    t = core.vitals_overview().text
    assert t.startswith("Body temperature is above range at 39.0 degrees Celsius, measured in the last minute;")
    # Every in-range vital is named, grouped by when it was measured; systolic and diastolic
    # pressure, from one cuff measurement, are named once.
    assert t.endswith(
        "Within range: heart rate, blood oxygen saturation and respiratory rate measured in the last minute; "
        "blood pressure measured 20 minutes ago."
    )
    assert "118" not in t and "70" not in t


def test_overview_names_only_what_needs_attention(core):
    for kind, v in [("heart_rate", 70), ("spo2", 91), ("resp_rate", 14), ("temp_c", 36.8), ("bp_sys", 118)]:
        core.ingest(kind, v)
    core.clock.advance(150)  # heart rate, spo2 and resp now stale (120 s); temp and BP still fresh
    core.ingest("spo2", 91)
    core.ingest("heart_rate", 0)  # fault
    ro = core.vitals_overview()
    t = ro.text
    assert "Blood oxygen saturation is below range at 91 percent, measured in the last minute; reference 94 to 100." in t
    assert "heart rate sensor reported a fault" in t
    assert "No current respiratory rate reading" in t
    assert "No diastolic blood pressure reading on record. It can be measured on request." in t
    assert "118" not in t and "36.8" not in t  # normal values are not read out
    assert t.endswith("Within range: body temperature and systolic blood pressure measured 2 minutes ago.")
    assert_grounded(ro)


def test_switching_scenario_jumps_without_rewriting_history():
    from choana.core.runtime import HealthRuntime

    rt = HealthRuntime("nominal", elapsed_min=10)
    before = len(rt.core.store.readings_since("CM-1", "spo2", 0))
    rt.set_scenario("hypoxia", elapsed_min=25)
    rows = rt.core.store.readings_since("CM-1", "spo2", 0)
    assert len(rows) == before + 1  # one new reading now, no second history
    assert rt.core.status("spo2") == "low" and float(rows[-1].value) < 90


@pytest.mark.parametrize(
    ("scenario", "kind", "status"),
    [("fever", "temp_c", "high"), ("hypoxia", "spo2", "low"), ("nominal", "spo2", "normal")],
)
def test_fully_developed_stage_changes_the_data_at_once(scenario, kind, status):
    from choana.core.runtime import HealthRuntime

    rt = HealthRuntime("nominal", elapsed_min=10)
    out = rt.set_scenario(scenario, stage="full")
    assert out["stage"] == "full"
    assert rt.core.status(kind) == status
    assert rt.snapshot()["scenario"] == {"name": scenario, "stage": "full", "description": out["description"]}


def test_hypoxia_fully_developed_escalates():
    from choana.core.runtime import HealthRuntime

    rt = HealthRuntime("nominal", elapsed_min=10)
    rt.set_scenario("hypoxia", stage="full")
    assert [e.cause_key for e in rt.core.store.escalations("CM-1")] == ["spo2"]


# ---- on-demand measurements and history -------------------------------------------------------


def test_profile_devices():
    p = load_profile()
    assert p.devices["bp_cuff"].on_demand and p.devices["bp_cuff"].vitals == ("bp_sys", "bp_dia")
    assert not p.devices["wearable"].on_demand
    assert p.vitals["heart_rate"].device == "wearable"


def test_blood_pressure_is_measured_only_on_request(core):
    sim = Simulator(core, "nominal", start=T0, baseline=True)
    core.clock.advance(3600)
    sim.run_until(T0 + 3600)
    bp = [r for r in core.store.history("CM-1", "bp_sys", 0)]
    assert len(bp) == 1 and bp[0].ts == T0  # the baseline only; continuous vitals streamed all hour
    assert len(core.store.history("CM-1", "heart_rate", 0)) > 300


def test_measurement_request_completes_and_reads_out(core):
    sim = Simulator(core, "nominal", start=T0)
    ro, mid = core.request_measurement("bp_sys", "CM-1")
    assert ro.template_id == "measurement.started"
    assert ro.text == "Blood pressure measurement started. It takes about 30 seconds; the result will be read out."
    again, same = core.request_measurement("bp_dia", "CM-1")  # same cuff: no second request
    assert again.template_id == "measurement.pending" and same == mid
    core.clock.advance(20)
    sim.run_until(core.clock.now())
    assert core.store.measurements("CM-1", "pending")  # not yet
    core.clock.advance(15)
    sim.run_until(core.clock.now())
    [m] = core.store.measurements("CM-1", "complete")
    assert m.id == mid and m.done_ts == T0 + 30
    out = core.measurement_readout(mid)
    assert re.fullmatch(
        r"Blood pressure measurement complete, 5 seconds ago: systolic blood pressure \d+, diastolic blood "
        r"pressure \d+ millimeters of mercury\. Both within the reference range\.",
        out.text,
    ), out.text
    assert_grounded(out)
    assert core.status("bp_sys") == "normal" and core.status("bp_dia") == "normal"


def test_continuous_vitals_need_no_measurement(core):
    ro, mid = core.request_measurement("heart_rate", "CM-1")
    assert mid is None and ro.template_id == "measurement.continuous"
    assert not core.store.measurements("CM-1")


def test_stale_on_demand_vital_says_it_can_be_measured(core):
    core.ingest("bp_sys", 118)
    core.clock.advance(2 * 3600)
    assert core.vital("bp_sys").text.endswith("It can be measured on request.")
    core.ingest("heart_rate", 70)
    core.clock.advance(600)
    assert "on request" not in core.vital("heart_rate").text


def test_history_lists_faults_without_values(core):
    core.ingest("heart_rate", 70)
    core.clock.advance(10)
    core.ingest("heart_rate", 0)  # implausible
    core.clock.advance(10)
    core.ingest("heart_rate", 72)
    h = core.history("heart_rate", 5)
    assert [(r["value"], r["quality"]) for r in h["readings"]] == [("70", "valid"), (None, "implausible"), ("72", "valid")]
    assert h["acquisition"] == "continuous" and h["normal"] == ["50", "100"]


def test_measure_tool():
    from choana.core.tools import HealthTools

    c = HealthCore(clock=VirtualClock(T0))
    t = HealthTools(c, "CM-1", Simulator(c, "nominal", start=T0))
    assert "blood pressure" in t.specs["measure_vital"].description
    r = t.call("measure_vital", {"kind": "bp_sys"})
    assert r["kind"] == "verified_utterance" and r["measurement_id"] == 1
    c.clock.advance(31)
    t.call("get_vital", {"kind": "bp_sys"})  # any call syncs the simulator, which completes it
    assert c.store.measurements("CM-1", "complete")


@pytest.mark.parametrize("said,n", [("I'd say a 4 out of 10", 4), ("Maybe one", 1), ("seven of ten", 7)])
def test_severity_from_crew_words(said, n):
    from choana.core.intake import parse_answer

    assert parse_answer(load_profile(), "severity", said) == n


@pytest.mark.parametrize("said", ["None", "Nothing else.", "No, that's it", "nope"])
def test_no_notes_in_crew_words(said):
    from choana.core.intake import parse_answer

    assert parse_answer(load_profile(), "notes", said) == ""


def test_clear_record_archives_then_starts_fresh(tmp_path):
    import sqlite3

    from choana.core.runtime import HealthRuntime

    rt = HealthRuntime("hypoxia", elapsed_min=30, db=str(tmp_path / "health.sqlite"))
    assert rt.core.store.escalations("CM-1")  # low oxygen escalated
    rt.core.mark_announced([1])
    out = rt.clear_record()
    assert out["cleared"]["escalations"] == 1 and out["archived_to"].endswith(".sqlite")
    archived = sqlite3.connect(out["archived_to"])
    assert archived.execute("SELECT COUNT(*) FROM escalations").fetchone()[0] == 1  # kept in the archive
    # The new record: the scenario starts again (so it escalates afresh), nothing else carried over.
    assert [e.id for e in rt.core.store.escalations("CM-1")] == [1]
    assert not rt.core.store.symptoms("CM-1") and not rt.core._announced
    assert rt.core.store.audit_log(1)[-1]["action"] == "record_cleared"


def test_clearing_is_not_a_model_tool(core):
    from choana.core.tools import tool_specs

    assert not [s for s in tool_specs(core) if "clear" in s.name or "delete" in s.name]
