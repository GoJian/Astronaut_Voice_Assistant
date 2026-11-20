# Choana architecture

*Status: accepted for Milestones 0–2, 2026-11-19. Revisit after the Milestone 4 comparison.*

## Problem

We want a voice agent a person can talk to all day, as naturally as Sesame's demo, during tasks where a wrong number, a skipped step, or a false "message sent" has real consequences. Two goals pull against each other:

- **Conversational quality** wants a fast, fluent, generative model in charge of what is said and when.
- **Operational safety** wants every fact about the vehicle, the procedure, and the comms link to come from a deterministic, auditable source, and never from a model's guess.

The baseline plan ([research-plan.md](research-plan.md)) resolved this by keeping natural conversation out of the procedure path. Here we keep both, by giving each layer authority over a different thing.

## Decision: three layers, with separate authority

```
 Headset / browser ──WebRTC──▶ L1 CONVERSATION (Spark 1, latency-critical)
                               VAD → Smart Turn → streaming ASR → fast LLM → TTS
                               turn-taking · backchannels · barge-in · "let me check"
                               Mode A: cascaded (Pipecat)  │  Mode B: full-duplex S2S (research)
                                     │ typed tool calls (MCP)  ▲ VerifiedUtterance
                                     ▼                         │ (template-rendered)
                               L0 MISSION CORE (deterministic, no ML)
                               procedure state machine · telemetry with freshness
                               handoff queue · audit log · independent STOP/MUTE
                               text UI connects here directly
                                     │ async jobs
                                     ▼
                               L2 DELIBERATION (Spark 2)
                               larger LLM · retrieval over procedures and manuals
                               cited drafts · ground-message drafting
 Spark 3: research lane (full-duplex models, CSM fine-tuning, evaluation replay)
```

| Layer | Has authority over | Never does |
|---|---|---|
| **L1 Conversation** | When to speak, how to phrase things, conversation flow, small talk | Say an operational fact it generated itself |
| **L0 Mission core** | Procedure revision and step, confirmations, telemetry values and freshness, message status (`drafted → queued → delivered → acknowledged`), the audit log | Run a machine-learning model |
| **L2 Deliberation** | Slow reasoning, retrieval, cited drafts | Talk to the user directly; write to L0 without L0 validating it |

## The four mechanisms

### 1. Two output channels

L1 can say anything conversational. Operational content (step text, a value with units, a delivery status) can only be spoken by passing L0's `VerifiedUtterance` to TTS **verbatim**. A `VerifiedUtterance` is rendered by L0 from a template and its typed data, and carries a provenance ID that appears in the audit log. The guarantee is structural: the LLM never holds the number as free text it could misquote.

To enforce this in the voice path, L1's tools return either `ConversationalHint` (the LLM can paraphrase it) or `VerifiedUtterance` (it bypasses the LLM's text and goes straight to TTS). The output stage refuses digits-plus-unit patterns in LLM-generated speech while a mission profile is active, and asks the user whether to read the verified value instead.

### 2. Audible provenance

Verified readouts are marked so the listener can hear them: a short, distinct earcon before the readout and/or a separate TTS voice or style. The **hypothesis for the paper** is that audible provenance reduces over-trust in fluent-but-unverified speech without slowing tasks down. It is measurable: task errors, how often people ask for verification, and subjective trust ratings.

### 3. One tool surface for every client (MCP)

L0 exposes its capabilities as an MCP server. The voice layer, the text UI, L2, and any future speech-to-speech model all call the same tools. Swapping the conversation model (cascaded or full-duplex, CSM or Magpie) leaves the safety logic untouched. That makes the Milestone 4 comparison a fair test.

### 4. Speak now, add verified detail as it arrives

Following Sesame's "search while speaking", L1 acknowledges immediately ("checking cabin pressure…") while L0 or L2 works, then speaks the verified readout when it arrives. A stale or missing value is said explicitly ("no reading in the last two minutes"); an old value is never presented as current.

## First L0 domain: simulated crew health

*Decided 2026-11-20.* Milestone 1 builds L0 around simulated crew health rather than a procedure checklist. Health exercises the same mechanisms (values with freshness, verified readouts, deterministic escalation, confirmation by the owner), and it makes the sharpest case for separating talking from knowing. The core records, reads back, flags and summarizes for a human clinician; nothing in the system diagnoses or recommends treatment. The procedure checklist becomes the second domain. Details: [health-module.md](health-module.md).

## How Milestone 2 enforces the two channels

*Built 2026-11-20* (`src/choana/voice/core_bridge.py`).
- **Readouts:** the LLM calls the core's tools (`choana.core.tools`, the same surface as the MCP server). Each verified readout is sent to the client as `choana-readout` and spoken verbatim as a `TTSSpeakFrame`, after a two-tone earcon. The LLM gets back only provenance IDs, never the text with the numbers. A readout that answers the question ends the turn without running the LLM again.
- **Output guard:** while the core is connected, every piece of model text passes a guard before TTS (`text_aggregation.py`). A sentence stating a health value is replaced; readouts never pass through the guard.
- **Intake:** the core asks its own questions, spoken verbatim; the model only maps the crew member's reply to the current step. Accepted answers may not outnumber the crew member's turns since the intake began. A severity must appear in their own last words, and so must the yes/no to the read-back. These checks exist because the model filled an intake in by itself in the first test (F19), and lost track of the step when it wrote the questions (F26).
- **Red flags from the crew member's own words:** every user message is screened by the core for red-flag phrases before the model sees it, and escalates at once (F24).
- **Status-claim guard:** model text claiming something is logged, confirmed, escalated or sent is blocked. Only a readout says that (F25).
- **Escalations:** open escalations are announced when a session starts and whenever a new one is raised.

## Safety properties carried over from the baseline

- A repeat, a pause, an interruption, or an unrelated speaker saying "done" never counts as a step confirmation. Only an L0 transition does, and it requires the confirming speaker to be the operator who owns the procedure (speaker verification is planned for Milestone 2).
- STOP/MUTE goes straight to L0 and the audio output (keyword spotter plus hardware button), bypassing the LLM, and it still works with every model down.
- The text UI talks directly to L0, so the core procedure flow keeps working with no voice or model available.
- Assistant audio yields to simulated crew communications and alarms.
- Raw audio is not persisted by default.

## Why cascaded first, full-duplex second

Open full-duplex models matured in 2026 (NVIDIA NemotronLabs VoiceChat with tool calling; PersonaPlex), and the 2026 literature converges on a *frontend–backend* split: a speech model handles the conversation and delegates to a text backend. That is exactly the L1/L0/L2 split above. We start with a cascaded L1 because each stage can be measured, swapped, and debugged separately, and because it gives us a latency baseline. Mode B replaces L1 with a full-duplex model behind the same MCP tools; DuplexJail-style spoken-interruption attacks and spurious starts become required test cases at that point.

## Hardware allocation

*Revised 2026-11-19 after measurement (lab notebook F8).*

| Node | Role | Why |
|---|---|---|
| Spark 1 | L1 LLM (conversation model), the Choana gateway, and later L0 | The LLM gets the GPU to itself |
| Spark 2 | L1 speech: streaming ASR and TTS | On a shared GPU, TTS waits for the LLM's ongoing generation (190–690 ms added to first audio). The direct QSFP link costs ~2 ms per request. |
| Spark 3 | L2 deliberation model, the eval judge, and the research lane | Large-model and experimental work off the critical path |
| Macs / Pis | Crew display, simulated Mission Control, remote audio endpoints | — |

We still do not split one model across nodes (tensor or pipeline parallelism): that adds network delay to every token. Splitting *stages* across nodes is different: one network hop per request, not per token, and it removes GPU contention between stages.

## Milestone 0 component choices (to be measured, not assumed)

| Stage | Choice | Alternatives kept open |
|---|---|---|
| VAD / end of turn | Silero + Smart Turn v3 (Pipecat defaults) | Tune or replace after measuring false turn ends |
| ASR | Nemotron Speech Streaming EN 0.6B, 160 ms chunks | Nemotron 3.5 ASR streaming (multilingual), Parakeet |
| LLM | Nemotron 3.5 Lightning 30B-A3B NVFP4, reasoning off | Qwen-class 30B MoE; a larger model in L2 |
| TTS | Magpie 357M, frame-level streaming (~130 ms to first audio) | Kokoro (CPU fallback), CSM-1B (fine-tune study), Kyutai TTS |

Measured results are recorded in [lab-notebook.md](lab-notebook.md).
