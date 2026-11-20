"""The voice layer's bridge to the mission core, and the output guard (Milestone 2).

The bridge's decision logic is pure, so these tests need no pipeline, model, or network.
"""

from __future__ import annotations

import asyncio

import pytest

from choana.core.clock import VirtualClock
from choana.core.health import HealthCore
from choana.core.tools import HealthTools, readouts_of
from choana.voice.core_bridge import (
    CoreBridge,
    check_intake_answer,
    crew_words_support,
    numbers_said,
    result_for_llm,
    run_llm_after,
    user_messages,
)
from choana.voice.text_aggregation import health_value_claim

T0 = 1_800_000_000.0


# ---- output guard ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Your heart rate is 72 beats per minute.",
        "It's about seventy-two bpm.",
        "Your oxygen saturation is ninety eight percent.",
        "Your blood oxygen looks like 97%.",
        "Temperature is 38.2 degrees Celsius.",
        "You're at thirty-seven point five degrees C.",
        "Blood pressure 120 over 80.",
        "That's 130 millimeters of mercury.",
        "You rated it 5 out of 10.",
        "Your pulse is probably around seventy.",
    ],
)
def test_guard_blocks_health_values(text):
    assert health_value_claim(text) is not None


@pytest.mark.parametrize(
    "text",
    [
        "The Moon is about three hundred eighty-four thousand kilometers away.",
        "The Moon reflects about 12 percent of sunlight.",
        "Two plus two is four.",
        "Olympus Mons is about 22 kilometers high.",
        "I'll check your heart rate.",
        "Let me look at your temperature over the last 30 minutes.",
        "Mars has a tilt of about 25 degrees.",
        "Your heart rate trend covers the last ten minutes.",
    ],
)
def test_guard_allows_other_numbers_and_mentions(text):
    assert health_value_claim(text) is None


# ---- crew's own words -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "said", "ok"),
    [
        ("yes", "Yes, that's right.", True),
        ("yes", "Yeah.", True),
        ("yes", "No, that's wrong.", False),
        ("yes", "Hmm, what was the severity again?", False),
        ("yes", None, False),
        ("yes", "That's not right.", False),
        ("no", "No.", True),
        ("no", "Yes.", False),
    ],
)
def test_crew_words_support(answer, said, ok):
    assert crew_words_support(answer, said) is ok


def test_numbers_said():
    assert numbers_said("About a four, maybe 5") == {4, 5}
    assert numbers_said("It's bad") == set()
    assert numbers_said("Like a 12") == set()  # off the 0-10 scale


def test_user_messages_reads_text_and_parts():
    msgs = [
        {"role": "system", "content": "x"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": [{"type": "text", "text": "about a four"}]},
    ]
    assert user_messages(msgs) == ["hello", "about a four"]


def test_one_answer_per_user_turn():
    # Turn 3 already answered a step; a second answer in the same turn is refused.
    assert check_intake_answer("onset", "within the last hour", 3, 3, "Stomach upset.") is not None
    assert check_intake_answer("onset", "within the last hour", 4, 3, "About an hour ago.") is None


def test_severity_must_be_what_the_crew_member_said():
    assert check_intake_answer("severity", "5", 5, 4, "About a four.") is not None
    assert check_intake_answer("severity", "4", 5, 4, "About a four.") is None


def test_confirm_needs_crew_yes():
    assert check_intake_answer("confirm", "yes", 6, 5, "What was the onset?") is not None
    assert check_intake_answer("confirm", "yes", 6, 5, "Yes, that's right.") is None


# ---- what the LLM sees and whether it speaks --------------------------------------------------


def test_readouts_end_the_turn_and_hide_their_text():
    core = HealthCore(clock=VirtualClock(T0))
    core.ingest("heart_rate", 72)
    result = HealthTools(core, "CM-1").call("get_vital", {"kind": "heart_rate"})
    assert run_llm_after(result) is False
    seen = result_for_llm(result)
    assert "72" not in str(seen)  # the model never holds the number
    assert seen["spoken_to_user"][0]["provenance_id"] == result["provenance_id"]


def test_hint_with_question_lets_llm_ask():
    core = HealthCore(clock=VirtualClock(T0))
    tools = HealthTools(core, "CM-1")
    assert run_llm_after(tools.call("start_symptom_intake")) is True
    for a in ["headache", "hours", "3", "none"]:
        r = tools.call("answer_symptom_intake", {"answer": a})
    assert r["step"] == "confirm" and run_llm_after(r) is False  # the core's read-back asks


def test_errors_let_llm_explain():
    assert run_llm_after({"kind": "error", "code": "x", "message": "y"}) is True


def test_empty_lists_are_verified_answers():
    core = HealthCore(clock=VirtualClock(T0))
    tools = HealthTools(core, "CM-1")
    for name, text in [("list_symptoms", "No symptoms on record."), ("list_escalations", "No escalations on record.")]:
        (ro,) = readouts_of(tools.call(name))
        assert ro["text"] == text


# ---- the bridge end to end (no pipeline) --------------------------------------------------------


class Recorder:
    def __init__(self):
        self.spoken: list[str] = []
        self.sent: list[dict] = []

    async def speak(self, text):
        self.spoken.append(text)

    async def send(self, data):
        self.sent.append(data)


def make_bridge():
    core = HealthCore(clock=VirtualClock(T0))
    rec = Recorder()
    return core, rec, CoreBridge(HealthTools(core, "CM-1"), rec.speak, rec.send)


def say(bridge, *turns):
    msgs = []
    for t in turns:
        msgs += [{"role": "user", "content": t}, {"role": "assistant", "content": "..."}]
    bridge.note_context(msgs)


def test_bridge_speaks_readouts_verbatim_and_tells_the_client():
    core, rec, bridge = make_bridge()
    core.ingest("spo2", 97)
    result = asyncio.run(bridge.call("get_vital", {"kind": "spo2"}))
    assert rec.spoken == [result["text"]]
    assert rec.sent[0]["type"] == "choana-readout" and rec.sent[0]["provenance_id"] == result["provenance_id"]


def test_bridge_refuses_an_intake_the_llm_answers_alone():
    core, _rec, bridge = make_bridge()
    say(bridge, "My stomach is upset, log it.")
    asyncio.run(bridge.call("start_symptom_intake", {}))
    assert asyncio.run(bridge.call("answer_symptom_intake", {"answer": "stomach upset"}))["kind"] == "hint"
    # Same turn: the LLM tries to supply the onset and a severity itself.
    r = asyncio.run(bridge.call("answer_symptom_intake", {"answer": "within the last hour"}))
    assert r["code"] == "needs_crew_words"
    assert core.intake_status("CM-1")["step"] == "onset"


def test_bridge_full_intake_from_crew_words():
    core, rec, bridge = make_bridge()
    turns = ["My stomach is upset, log it."]
    say(bridge, *turns)
    asyncio.run(bridge.call("start_symptom_intake", {}))
    asyncio.run(bridge.call("answer_symptom_intake", {"answer": "stomach upset"}))
    for said, answer in [("An hour ago", "within the last hour"), ("About a four", "4"), ("Nothing else", "none"), ("Yes, that's right", "yes")]:
        turns.append(said)
        say(bridge, *turns)
        r = asyncio.run(bridge.call("answer_symptom_intake", {"answer": answer}))
        assert r["kind"] == "hint", r
    (s,) = core.store.symptoms("CM-1")
    assert s.severity == 4
    assert rec.spoken[-1].startswith("Logged: stomach upset or nausea")


def test_bridge_announces_new_escalations_once():
    core, rec, bridge = make_bridge()
    core.ingest("spo2", 85)

    async def run():
        task = asyncio.create_task(bridge.watch_escalations(interval=0.01))
        await asyncio.sleep(3.1)
        task.cancel()

    asyncio.run(run())
    assert len([t for t in rec.spoken if t.startswith("Escalation 1")]) == 1


def test_open_escalations_are_announced_at_session_start():
    core = HealthCore(clock=VirtualClock(T0))
    core.ingest("spo2", 85)  # raised before the session
    core.ingest("heart_rate", 140)
    core.acknowledge(2, "cmo", role="cmo")  # already handled: not announced
    rec = Recorder()
    bridge = CoreBridge(HealthTools(core, "CM-1"), rec.speak, rec.send)

    async def run():
        task = asyncio.create_task(bridge.watch_escalations(interval=0.01))
        await asyncio.sleep(3.1)
        task.cancel()

    asyncio.run(run())
    assert [t.split(" to ")[0] for t in rec.spoken] == ["Escalation 1"]


def test_get_vitals_leads_with_open_escalations():
    core = HealthCore(clock=VirtualClock(T0))
    core.ingest("spo2", 85)
    ros = readouts_of(HealthTools(core, "CM-1").call("get_vitals"))
    assert ros[0]["template_id"] == "escalation.status"
