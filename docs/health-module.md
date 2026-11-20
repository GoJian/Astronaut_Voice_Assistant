# Mission core, Milestone 1: the simulated crew-health module

*Status: built 2026-11-20 (Milestone 1). Connected to the voice layer and the web panel in Milestone 2, the same day; see the end of this page.*

> **Simulated data and fictional reference ranges.** This module does not diagnose, does not give medical advice, and must not be used to make decisions about anyone's health. Its reference ranges are rough, generic values chosen for a research prototype and have not been reviewed by a clinician.

## Why health is the first domain

Health monitoring exercises every mechanism the mission core exists for: values with units and freshness, sensor faults, verified readouts, deterministic escalation, a structured confirmation, and a strict line between recording and judging. It also produces the clearest example for the paper of why a fluent model must not be the authority. A misread oxygen saturation, or a confident diagnosis, is exactly the failure Choana is designed to prevent.

## Who has authority over what

| Job | Owner |
|---|---|
| Store vitals and symptoms, with units, timestamps, source | L0 (`choana.core.health`) |
| Decide current, stale, missing, sensor fault; above, below or within range | L0, from the versioned profile |
| Raise an escalation when a vital crosses a critical limit, or a red-flag symptom is reported | L0, deterministic rules |
| Speak any value, status or age | L0 verified readout, spoken verbatim |
| Ask the intake questions naturally, keep the person company | the language model (Milestone 2), using L0's hints |
| Acknowledge an escalation | the crew medical officer, through the text UI only |
| Diagnose or recommend treatment | **nobody in the system**: a human clinician |

## Components

| File | What it does |
|---|---|
| `src/choana/core/profiles/crew_health_v0_3.yaml` | The versioned profile. For each vital it gives the unit and four limits. A value outside the **plausible** range is a sensor fault. Outside the **normal** range it is reported as above or below. Outside the **critical** limits it is escalated. Older than **max age** it is stale. The profile also lists the symptom categories (with red flags), the onset options and the severity scale. The loader rejects ranges that don't nest. Since 0.2 each vital names its **device**: the wearable streams continuously; the blood-pressure cuff measures on demand (30 s). |
| `profile.py` | Loads and validates the profile. Every readout records `profile_ref` (`crew-health@0.3`). |
| `store.py` | SQLite: readings, symptoms, escalations, measurements, readouts, audit. Append-only, except for acknowledging an escalation and starting a new record (the panel's "Clear records", which first archives the old record to a file). |
| `readouts.py` | Pure renderers from typed data to `(template_id, text, values)`. `VerifiedUtterance` (spoken verbatim) and `Hint` (may be paraphrased). |
| `intake.py` | The symptom-intake steps and per-step validation. |
| `health.py` | `HealthCore`: ingestion, status, readouts, trends, intake, escalations, summary, audit. |
| `simulator.py` | Deterministic synthetic vitals for a fictional crew member, across five scenarios: `nominal`, `fever`, `hypoxia`, `sensor_dropout`, `sensor_fault`. |
| `cli.py` | Text UI (`python -m choana.core`). It runs on simulated time and needs no network or model. |
| `mcp_server.py` | MCP tool surface (`python -m choana.core.mcp_server`). |

## Safety properties, each pinned by a test (`tests/test_core_health.py`)

- **Stale data is never presented as current.** For example: "No current blood oxygen saturation reading. The last one was 97 percent, 2 minutes ago, older than the 2 minutes limit."
- **A sensor fault is never spoken as a value.** An implausible reading is stored and flagged. The readout says the reading was rejected and falls back to the last valid one, with its age.
- **The spoken value is the checked value.** Readings are stored at the profile's display precision. A raw 89.6 % is therefore never read out as "90 percent, below the critical limit of 90" (this was found in the first run).
- **Every number in a readout comes from its typed values.** Every readout is stored under its `provenance_id` and appears in the audit log.
- **Nothing is logged without the owner's confirmation** of a read-back rendered by the core. A "yes" at another step is rejected, not taken as consent. Only the crew member who started the intake can answer it.
- **Red-flag symptoms escalate at the category step,** before the rest of the intake, and the escalation stands even if the intake is cancelled.
- **Escalations are honest about their status.** An escalation reads "raised" (not yet acknowledged) or "acknowledged", and never "sent" or "delivered": there is no real recipient. There is one escalation per episode, and a vital must return inside its limits before it can escalate again.
- **Only the crew medical officer can acknowledge.** Refusals are audited.
- **Readings stamped in the future are rejected.**
- **The MCP surface has no tool to acknowledge, edit, delete or change ranges,** and no tool takes an identity argument. The operator is bound to the session when the server starts.
- **The text UI works with networking disabled.** The test replaces `socket.socket`.

## The MCP tools

`get_vitals`, `get_vital(kind)`, `measure_vital(kind)`, `get_trend(kind, minutes)`, `start_symptom_intake`, `answer_symptom_intake(answer)`, `cancel_symptom_intake`, `list_symptoms`, `list_escalations`, `draft_health_summary`.

Results are JSON, in one of three kinds:
- `{"kind": "verified_utterance", provenance_id, template_id, text, values, profile_ref, ts}`: speak or show it verbatim.
- `{"kind": "hint", step, prompt, options, done, readouts: [...]}`: the prompt may be paraphrased, but the readouts may not.
- `{"kind": "error", code, message}`.

## Try it

```bash
python -m choana.core --scenario hypoxia --warmup 25m
crew> vitals
crew> trend spo2 20
crew> symptom            # guided intake; answers like: headache / hours / 3 / none / yes
crew> role cmo
cmo> escalations
cmo> ack 1
cmo> summary
cmo> audit
```

## Open questions, before any real data

- **Encryption at rest and a retention policy** for the SQLite file. Raw audio is already not stored.
- **Missing data for a critical sensor** is reported as stale but does not escalate. Should a long dropout of the oxygen sensor escalate?
- **Operator identity** is currently whoever starts the session. Milestone 2 adds speaker verification before a voice "yes" can confirm anything.
- **The reference ranges need review by a clinician** before anything beyond simulation. Diagnosis or treatment recommendations would make this medical-device software, which is out of scope.
- **A real sensor** (wearable or pulse oximeter) would plug in at `HealthCore.ingest`, read-only, with the source recorded.

## Milestone 2: voice and panel

- **Voice:** the conversation LLM calls the tools above through `choana.voice.core_bridge`. Readouts are spoken verbatim, after an earcon, and shown as VERIFIED in the transcript. The core asks the intake questions itself, and every user message is screened for red-flag phrases before the model sees it. The model's own text passes two guards: no health values, and no claims that something was logged or sent. Intake answers must come from the crew member's own words (lab notebook F19, F24–F27).
- **Panel:** the web UI's crew-health column polls `GET /api/health`. It shows each vital with its status chip (normal, high, low, stale, no data, sensor fault), its age and its reference range, plus escalations (raised or acknowledged), logged symptoms, and any intake in progress. A simulation control switches scenarios (`POST /api/health/scenario`).
- **Shared state:** the gateway holds one `HealthRuntime`, so every voice session and the panel see the same data. It is in memory by default (`CHOANA_HEALTH_DB` for a file); `CHOANA_HEALTH=0` restores the Milestone 0 behaviour.
- **Two ways to read a sensor (profile 0.2):** continuous vitals (heart rate, oxygen, breathing rate, temperature) stream from the wearable, so the latest reading is always there to read. Blood pressure is measured on request: `measure_vital` or the panel's Measure button records a request in the core. The device (simulated) returns the result 30 s later, and the voice session reads it out (`measurement.result`).
- **The overview names every vital:** what needs attention with its value, then the in-range vitals by name, grouped by when they were measured (lab F31).
- **The core asks its own yes/no questions (profile 0.3, lab F32).** A red-flag check word ("breathe", "chest") without a full red-flag phrase makes the core ask, for example, "Are you having trouble breathing?"; a yes escalates. After a vital escalation it asks about the related red flag. This is the safety net for speech recognition that drops words like "can't".
- **Intake behaviour (lab F32):** every symptom named in the crew member's words is logged, one at a time. Answers are parsed from the crew member's own words, not the model's. "No" at the read-back asks what to correct. An intake left behind (90 s, 3 turns, or a new one started) is set aside and the crew member is told.
- **History:** clicking a vital in the panel shows its readings over 30 minutes, 2 hours or 12 hours, with the reference band and faults marked (`GET /api/health/history`). Logged symptoms and escalations show their clock times. On jspark1 the record is a file (`CHOANA_HEALTH_DB`), so it survives restarts.
- **Scripted checks:** `scripts/health_dialog.py` runs a typed conversation against the live gateway and prints MODEL, VERIFIED and GUARD lines, then the core's record. `scripts/webrtc_smoke.py` checks that a readout is spoken verbatim and that the model added no values (14 checks).
