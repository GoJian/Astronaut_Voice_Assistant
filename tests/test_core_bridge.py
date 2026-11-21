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
    intake_question,
    numbers_said,
    result_for_llm,
    run_llm_after,
    user_messages,
)
from choana.voice.text_aggregation import health_value_claim, status_claim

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


def test_answers_cannot_outpace_the_crew_member():
    # Intake started in user turn 3; one answer is allowed in that turn...
    assert check_intake_answer("category", "stomach upset", 3, 3, 0, "Stomach upset, log it.") is None
    # ...but not a second (the LLM inventing the onset, lab F19).
    assert check_intake_answer("onset", "within the last hour", 3, 3, 1, "Stomach upset, log it.") is not None
    # A late category plus the onset in the next message is fine.
    assert check_intake_answer("onset", "just now", 4, 3, 1, "A few minutes ago.") is None
    assert check_intake_answer("severity", "6", 4, 3, 2, "A few minutes ago, about a six.") is not None


def test_severity_must_be_what_the_crew_member_said():
    assert check_intake_answer("severity", "5", 5, 3, 2, "About a four.") is not None
    assert check_intake_answer("severity", "4", 5, 3, 2, "About a four.") is None


def test_confirm_needs_crew_yes():
    assert check_intake_answer("confirm", "yes", 6, 3, 3, "What was the onset?") is not None
    assert check_intake_answer("confirm", "yes", 6, 3, 3, "Yes, that's right.") is None


# ---- what the LLM sees and whether it speaks --------------------------------------------------


def test_readouts_end_the_turn_and_hide_their_text():
    core = HealthCore(clock=VirtualClock(T0))
    core.ingest("heart_rate", 72)
    result = HealthTools(core, "CM-1").call("get_vital", {"kind": "heart_rate"})
    assert run_llm_after(result) is False
    seen = result_for_llm(result)
    assert "72" not in str(seen)  # the model never holds the number
    assert seen["spoken_to_user"][0]["provenance_id"] == result["provenance_id"]


def test_core_asks_intake_questions_itself():
    core = HealthCore(clock=VirtualClock(T0))
    tools = HealthTools(core, "CM-1")
    r = tools.call("start_symptom_intake")
    assert intake_question(r) == "What's the symptom?" and run_llm_after(r) is False
    r = tools.call("answer_symptom_intake", {"answer": "headache"})
    assert intake_question(r).startswith("Logging headache. When did it start: in the last few minutes")
    assert "asked_by_core" in result_for_llm(r)
    for a in ["hours", "3", "none"]:
        r = tools.call("answer_symptom_intake", {"answer": a})
    assert r["step"] == "confirm" and intake_question(r) is None and run_llm_after(r) is False


def test_refused_intake_answer_is_reasked_by_the_core():
    _core, rec, bridge = make_bridge()
    say(bridge, "I have a headache, log it")
    asyncio.run(bridge.call("start_symptom_intake", {}))
    asyncio.run(bridge.call("answer_symptom_intake", {"answer": "headache"}))
    say(bridge, "I have a headache, log it", "Maybe a six")
    r = asyncio.run(bridge.call("answer_symptom_intake", {"answer": "6"}))  # wrong step: onset expected
    assert r["kind"] == "error" and run_llm_after(r) is False
    assert rec.spoken[-1].startswith("Sorry, I didn't get that. When did it start")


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
    assert core.intake_status("CM-1")["step"] == "onset"  # the core took the symptom from the crew's words
    # Restating it is ignored, silently.
    assert asyncio.run(bridge.call("answer_symptom_intake", {"answer": "stomach upset"}))["kind"] == "ignored"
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
    assert len([t for t in rec.spoken if t.startswith("Escalated to the crew medical officer")]) == 1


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
    # Announced, then the core checks on the crew member about the related red flag.
    assert [t.split(" to ")[0] for t in rec.spoken] == ["Escalated", "How are you feeling? Are you having trouble breathing?"]
    assert "blood oxygen" in rec.spoken[0]


def test_completed_measurements_are_read_out_once_and_old_ones_not():
    core = HealthCore(clock=VirtualClock(T0))
    _, old = core.request_measurement("bp_sys", "CM-1")
    core.clock.advance(30)
    core.complete_measurement(old, {"bp_sys": 118, "bp_dia": 76}, T0 + 30, "sim")  # before the session
    rec = Recorder()
    bridge = CoreBridge(HealthTools(core, "CM-1"), rec.speak, rec.send)
    _, mid = core.request_measurement("bp_sys", "CM-1")
    core.complete_measurement(mid, {"bp_sys": 150, "bp_dia": 80}, T0 + 30, "sim")

    async def run():
        task = asyncio.create_task(bridge.watch_escalations(interval=0.01))
        await asyncio.sleep(3.1)
        task.cancel()

    asyncio.run(run())
    said = [t for t in rec.spoken if t.startswith("Blood pressure measurement complete")]
    assert len(said) == 1 and "systolic blood pressure 150" in said[0]
    assert "Systolic blood pressure: above the reference range of 90 to 140." in said[0]


def test_get_vitals_leads_with_open_escalations_then_one_overview():
    core = HealthCore(clock=VirtualClock(T0))
    core.ingest("spo2", 85)
    ros = readouts_of(HealthTools(core, "CM-1").call("get_vitals"))
    assert [r["template_id"] for r in ros] == ["escalation.status", "vitals.overview"]


# ---- red flags in the crew member's own words -------------------------------------------------


@pytest.mark.parametrize(
    ("said", "category"),
    [
        ("I have some chest pain, please log it.", "chest_pain"),
        ("I can't breathe very well", "breathing_difficulty"),
        ("I think I passed out for a second", "fainting"),
        ("What if I have a heart attack?", "chest_pain"),  # hypotheticals err on the side of escalating
    ],
)
def test_red_flag_words_escalate_without_an_intake(said, category):
    core = HealthCore(clock=VirtualClock(T0))
    (ro,) = core.screen_words("CM-1", said)
    assert ro.template_id == "escalation.status"
    (esc,) = core.store.escalations("CM-1")
    assert esc.cause_key == category and esc.status == "raised"


@pytest.mark.parametrize("said", ["No chest pain at all.", "I don't have chest pain", "I'm confused about the procedure", "I can't see the panel"])
def test_negated_or_unrelated_words_do_not_escalate(said):
    core = HealthCore(clock=VirtualClock(T0))
    assert core.screen_words("CM-1", said) == []


def test_red_flag_escalates_once_then_intake_does_not_duplicate():
    core = HealthCore(clock=VirtualClock(T0))
    core.screen_words("CM-1", "my chest hurts")
    core.screen_words("CM-1", "chest pain again")
    core.start_intake("CM-1")
    core.answer_intake("CM-1", "chest pain")
    assert len(core.store.escalations("CM-1")) == 1


def test_bridge_screens_each_user_message_once():
    _core, _rec, bridge = make_bridge()
    msgs = [{"role": "user", "content": "I have some chest pain"}]
    first = bridge.screen(msgs)
    again = bridge.screen(msgs)  # same message (e.g. a speculative context frame first)
    assert len(first) == 1 and again == []



@pytest.mark.parametrize(
    "text",
    [
        "Chest pain is now logged in your symptom record.",
        "The read-back is confirmed.",
        "I've logged that for you.",
        "Your symptom has been recorded.",
        "I have escalated it to the medical officer.",
        "The message was sent.",
        "I logged it.",
    ],
)
def test_guard_blocks_claims_of_record_actions(text):
    assert status_claim(text) is not None


@pytest.mark.parametrize(
    "text",
    ["I'll log that for you.", "Would you like me to log it?", "Let's get that logged.", "What's the symptom?", "Is that right?"],
)
def test_guard_allows_intentions_and_questions(text):
    assert status_claim(text) is None


def test_session_end_cancels_open_intake():
    core, _rec, bridge = make_bridge()
    core.start_intake("CM-1")
    bridge.close()
    assert core.intake_status("CM-1")["active"] is False


def test_category_named_in_the_request_is_taken_from_crew_words():
    _core, rec, bridge = make_bridge()
    say(bridge, "I have some chest pain, please log it.")
    r = asyncio.run(bridge.call("start_symptom_intake", {}))
    assert r["step"] == "onset"
    assert rec.spoken[-1].startswith("Logging chest pain. When did it start")
    say(bridge, "I have some chest pain, please log it.", "A few minutes ago.")
    assert asyncio.run(bridge.call("answer_symptom_intake", {"answer": "just now"}))["step"] == "severity"


@pytest.mark.parametrize(("said", "cat"), [("I've got a headache", "headache"), ("my back pain is back", "back_pain"), ("I feel off", None)])
def test_category_in_words(said, cat):
    assert HealthCore(clock=VirtualClock(T0)).category_in_words(said) == cat


# ---- lab F32: the live dialog of 2026-11-20 08:27 ---------------------------------------------
# Speech recognition finals, as the gateway received them.
SYMPTOMS_SAID = (
    "Um. I feel like um. They the And my eyes are red. I feel like uh three people I couldn't sleep. "
    "Um. And my um My feet feels cold. And uh. Not so normal. Yeah, don't feel Don't feel like eating "
    "or feeling hungry"
)
BREATHING_SAID = "Hey um, I feel like Um. Breathe very well."  # "can't" was lost


def msgs(*turns):
    out = []
    for t in turns:
        out += [{"role": "user", "content": t}, {"role": "assistant", "content": "..."}]
    return out


def test_every_symptom_described_is_heard_and_logged_one_at_a_time():
    core, rec, bridge = make_bridge()
    turns = [SYMPTOMS_SAID]
    say(bridge, *turns)
    r = asyncio.run(bridge.call("start_symptom_intake", {}))
    assert r["step"] == "onset"
    assert rec.spoken[-1].startswith(
        "I heard eye irritation, trouble sleeping, feeling cold and loss of appetite. "
        "I'll log them one at a time, starting with eye irritation. When did it start:"
    )
    for said, answer in [("Within the last few minutes", "just now"), ("Maybe one", "1"), ("None", "none"), ("Yes", "yes")]:
        turns.append(said)
        say(bridge, *turns)
        r = asyncio.run(bridge.call("answer_symptom_intake", {"answer": answer}))
    assert [s.category for s in core.store.symptoms("CM-1")] == ["eye_irritation"]
    assert rec.spoken[-2].startswith("Logged: eye irritation")
    assert rec.spoken[-1].startswith("Next: trouble sleeping. When did it start:")
    assert core.intake_status("CM-1")["queue"] == ["feeling_cold", "appetite_loss"]


def test_typed_words_without_apostrophes_still_match():
    core = HealthCore(clock=VirtualClock(T0))
    assert core.categories_in_words("I couldnt sleep and dont feel like eating") == ["sleep_problem", "appetite_loss"]


def test_the_llm_is_told_what_the_core_said():
    from pipecat.processors.aggregators.llm_context import LLMContext

    _core, _rec, bridge = make_bridge()
    bridge.context = LLMContext(messages=msgs(BREATHING_SAID))
    bridge.plan_turn(bridge.context.get_messages())
    bridge.context.add_message({"role": "user", "content": "Yes"})
    plan = bridge.plan_turn(bridge.context.get_messages())
    asyncio.run(bridge.deliver(plan.readouts))
    last = bridge.context.get_messages()[-1]
    assert last["role"] == "developer" and "difficulty breathing" in last["content"]
    assert plan.say == []  # no intake notice in the middle of a red-flag check


def test_garbled_breathing_complaint_makes_the_core_ask_and_yes_escalates():
    core, _rec, bridge = make_bridge()
    plan = bridge.plan_turn(msgs(BREATHING_SAID))
    assert plan.say == ["Are you having trouble breathing?"] and plan.run_llm is False
    assert not core.store.escalations("CM-1")
    plan = bridge.plan_turn(msgs(BREATHING_SAID, "Yes."))
    assert plan.run_llm is True
    [ro] = plan.readouts
    assert ro["text"] == "Escalated to the crew medical officer: difficulty breathing, confirmed by the crew member when asked. Not yet acknowledged."
    assert core.store.open_escalation("CM-1", "symptom", "breathing_difficulty")


def test_no_to_a_check_question_escalates_nothing():
    core, _rec, bridge = make_bridge()
    bridge.plan_turn(msgs("I'm a bit short on breath after the workout"))
    plan = bridge.plan_turn(msgs("I'm a bit short on breath after the workout", "No, I'm fine."))
    assert plan.readouts == [] and not core.store.escalations("CM-1")


@pytest.mark.parametrize("said", ["What's my breathing rate?", "Measure my blood pressure", "How is my blood oxygen?"])
def test_asking_about_a_vital_is_not_a_check_word(said):
    _core, _rec, bridge = make_bridge()
    plan = bridge.plan_turn(msgs(said))
    assert plan.say == [] and plan.run_llm is True


def test_an_intake_the_conversation_left_is_set_aside_not_filled_with_a_new_complaint():
    core, _rec, bridge = make_bridge()
    turns = ["I couldn't sleep, log it"]
    say(bridge, *turns)
    asyncio.run(bridge.call("start_symptom_intake", {}))
    for said, answer in [("A few hours ago", "hours"), ("Two", "2")]:
        turns.append(said)
        say(bridge, *turns)
        asyncio.run(bridge.call("answer_symptom_intake", {"answer": answer}))
    assert core.intake_status("CM-1")["step"] == "notes"
    for said in ["How am I doing?", "Measure my blood pressure", "What do you think it is?"]:
        core.clock.advance(20)
        turns.append(said)
        plan = bridge.plan_turn(msgs(*turns))
    assert plan.say == ["The unfinished entry for trouble sleeping was set aside and not logged. Say if you want to log it."]
    assert core.intake_status("CM-1")["active"] is False and not core.store.symptoms("CM-1")


def test_an_intake_times_out():
    core, _rec, bridge = make_bridge()
    say(bridge, "I have a headache, log it")
    asyncio.run(bridge.call("start_symptom_intake", {}))
    core.clock.advance(160)  # the live gap between the notes question and the next words
    say(bridge, "I have a headache, log it", "breathe very well")
    r = asyncio.run(bridge.call("answer_symptom_intake", {"answer": "within the last hour"}))
    assert r["code"] == "expired"
    assert "headache timed out" in intake_question(r) and not core.store.symptoms("CM-1")


def test_no_at_the_read_back_asks_what_to_change():
    core, rec, bridge = make_bridge()
    turns = ["I have a headache, log it"]
    say(bridge, *turns)
    asyncio.run(bridge.call("start_symptom_intake", {}))
    for said, answer in [("An hour ago", "within the last hour"), ("Three", "3"), ("breathe very well", "breathe very well")]:
        turns.append(said)
        say(bridge, *turns)
        asyncio.run(bridge.call("answer_symptom_intake", {"answer": answer}))
    turns.append("No please not very well.")
    say(bridge, *turns)
    r = asyncio.run(bridge.call("answer_symptom_intake", {"answer": "no"}))
    assert r["step"] == "correct" and rec.spoken[-1].startswith("What should I change")
    turns.append("The note")
    say(bridge, *turns)
    r = asyncio.run(bridge.call("answer_symptom_intake", {"answer": "the note"}))
    assert r["step"] == "notes" and rec.spoken[-1] == "Okay. Anything else to note? Say none to skip."
    turns.append("None")
    say(bridge, *turns)
    r = asyncio.run(bridge.call("answer_symptom_intake", {"answer": "none"}))
    assert r["step"] == "confirm"  # straight back to the read-back
    assert rec.spoken[-1] == "About to log: headache, started within the last hour, severity 3 out of 10. Is that right?"
    turns.append("Yes")
    say(bridge, *turns)
    asyncio.run(bridge.call("answer_symptom_intake", {"answer": "yes"}))
    assert [s.notes for s in core.store.symptoms("CM-1")] == [""]


def test_no_naming_the_part_goes_straight_to_it():
    _core, rec, bridge = make_bridge()
    turns = ["I have a headache, log it"]
    say(bridge, *turns)
    asyncio.run(bridge.call("start_symptom_intake", {}))
    for said, answer in [("An hour ago", "within the last hour"), ("Three", "3"), ("None", "none"), ("No, the severity is wrong", "no")]:
        turns.append(said)
        say(bridge, *turns)
        r = asyncio.run(bridge.call("answer_symptom_intake", {"answer": answer}))
    assert r["step"] == "severity" and rec.spoken[-1].startswith("Okay. How bad is it")


def test_cancel_is_said_by_the_core():
    _core, rec, bridge = make_bridge()
    say(bridge, "I have a headache, log it")
    asyncio.run(bridge.call("start_symptom_intake", {}))
    asyncio.run(bridge.call("cancel_symptom_intake", {}))
    assert rec.spoken[-1] == "Not logged. Start again whenever you like."


def test_intake_answers_come_from_crew_words_not_the_llm():
    core, rec, bridge = make_bridge()
    turns = [SYMPTOMS_SAID]
    say(bridge, *turns)
    asyncio.run(bridge.call("start_symptom_intake", {}))
    turns.append("Please log them.")
    say(bridge, *turns)
    # Live: the LLM passed "a day or more ago" for this. The crew member gave no onset.
    r = asyncio.run(bridge.call("answer_symptom_intake", {"answer": "a day or more ago"}))
    assert r["kind"] == "error" and core.intake_status("CM-1")["step"] == "onset"
    assert rec.spoken[-1].startswith("Sorry, I didn't get that. When did it start")
    turns.append("Just within the last few minutes")
    say(bridge, *turns)
    r = asyncio.run(bridge.call("answer_symptom_intake", {"answer": "a few hours ago"}))  # the LLM is wrong again
    assert core.intake_status("CM-1")["step"] == "severity"
    answers = [a["detail"] for a in core.store.audit_log(50) if a["action"] == "intake_answer"]
    assert answers[-1] == {"step": "onset", "value": "just_now"}


def test_a_yes_to_a_check_question_is_not_an_intake_answer():
    core, _rec, bridge = make_bridge()
    turns = ["I couldn't sleep, log it"]
    say(bridge, *turns)
    asyncio.run(bridge.call("start_symptom_intake", {}))
    turns.append(BREATHING_SAID)
    bridge.plan_turn(msgs(*turns))
    turns.append("Yes")
    plan = bridge.plan_turn(msgs(*turns))
    assert plan.readouts  # escalated
    r = asyncio.run(bridge.call("answer_symptom_intake", {"answer": "yes"}))
    assert r["kind"] == "ignored" and core.intake_status("CM-1")["step"] == "onset"


def test_speaking_first_does_not_silence_an_open_escalation():
    core = HealthCore(clock=VirtualClock(T0))
    core.ingest("spo2", 85)  # raised before the session
    rec = Recorder()
    bridge = CoreBridge(HealthTools(core, "CM-1"), rec.speak, rec.send)
    bridge.plan_turn(msgs("Hi Choana."))  # the crew member speaks before the watcher's first pass

    async def run():
        task = asyncio.create_task(bridge.watch_escalations(interval=0.01))
        await asyncio.sleep(3.1)
        task.cancel()

    asyncio.run(run())
    assert rec.spoken[0].startswith("Escalated to the crew medical officer: blood oxygen saturation")
    assert rec.spoken[1] == "How are you feeling? Are you having trouble breathing?"


def test_logging_right_after_a_yes_to_a_check_uses_that_symptom():
    _core, rec, bridge = make_bridge()
    bridge.plan_turn(msgs(BREATHING_SAID))
    bridge.plan_turn(msgs(BREATHING_SAID, "A little, yes."))
    say(bridge, BREATHING_SAID, "A little, yes.")
    r = asyncio.run(bridge.call("start_symptom_intake", {}))
    assert r["step"] == "onset" and rec.spoken[-1].startswith("Logging difficulty breathing. When did it start")


def test_fragmented_speech_does_not_set_an_intake_aside():
    """Live (lab F33): hesitant speech arrived as three short turns within seconds."""
    core, _rec, bridge = make_bridge()
    turns = ["I have a headache, log it"]
    say(bridge, *turns)
    asyncio.run(bridge.call("start_symptom_intake", {}))
    for said in ["Um.", "So", "A few hours ago"]:
        core.clock.advance(3)
        turns.append(said)
        plan = bridge.plan_turn(msgs(*turns))
    assert plan.say == [] and core.intake_status("CM-1")["active"]


def run_watcher(bridge, seconds=3.1):
    async def run():
        task = asyncio.create_task(bridge.watch_escalations(interval=0.01))
        await asyncio.sleep(seconds)
        task.cancel()

    asyncio.run(run())


def test_an_escalation_is_read_in_full_once_then_briefly_reminded():
    """Live (lab F33): each reconnect, and each 'how am I doing', re-read every escalation."""
    core = HealthCore(clock=VirtualClock(T0))
    core.ingest("spo2", 85)
    core.screen_words("CM-1", "I can't breathe")
    first = Recorder()
    run_watcher(CoreBridge(HealthTools(core, "CM-1"), first.speak, first.send))
    assert [t.split(":")[0] for t in first.spoken[:2]] == ["Escalated to the crew medical officer"] * 2
    # "How am I doing?" right after: the overview alone; the escalations were just announced.
    ros = readouts_of(HealthTools(core, "CM-1").call("get_vitals"))
    assert [r["template_id"] for r in ros] == ["vitals.overview"]
    # Reconnect a minute later: nothing is re-read.
    core.clock.advance(60)
    again = Recorder()
    run_watcher(CoreBridge(HealthTools(core, "CM-1"), again.speak, again.send))
    assert again.spoken == []
    # "How am I doing?" a minute on: one short reminder line, then the overview.
    ros = readouts_of(HealthTools(core, "CM-1").call("get_vitals"))
    assert [r["template_id"] for r in ros] == ["escalation.reminder", "vitals.overview"]
    # After 10 minutes, a reconnect gets one short reminder, with no values and no follow-up.
    core.clock.advance(600)
    later = Recorder()
    run_watcher(CoreBridge(HealthTools(core, "CM-1"), later.speak, later.send))
    assert later.spoken == [
        "Still open with the crew medical officer, not yet acknowledged: low blood oxygen saturation and difficulty breathing."
    ]


def test_intake_does_not_start_without_the_crew_members_agreement():
    """Lab F34: after tool-only turns the LLM started the intake on a bare complaint."""
    core, rec, bridge = make_bridge()
    say(bridge, "My stomach is not feeling great.")
    r = asyncio.run(bridge.call("start_symptom_intake", {}))
    assert r["kind"] == "error" and r["code"] == "needs_consent" and run_llm_after(r) is True
    assert core.intake_status("CM-1")["active"] is False and not rec.spoken
    say(bridge, "My stomach is not feeling great.", "Yes, please log it.")
    r = asyncio.run(bridge.call("start_symptom_intake", {}))
    assert r["step"] == "onset" and rec.spoken[-1].startswith("Logging stomach upset")


def test_consent_words():
    from choana.voice.core_bridge import crew_agreed_to_log

    for said in ["Yes, please log it.", "Please log a headache for me.", "Sure.", "Go ahead", "OK", "yeah do it", None]:
        assert crew_agreed_to_log(said), said
    for said in ["My stomach is not feeling great.", "I've got a headache and my eyes are itchy.", "Is my temperature going up?"]:
        assert not crew_agreed_to_log(said), said
