# Astronaut Voice Assistant: Research and Implementation Plan

**Status:** Research and design proposal, recorded November 19, 2026 (America/Denver). No implementation, deployment, hardware validation, or flight qualification is implied. [AGENTS.md](../AGENTS.md) is the entry point for agents continuing the work.

## Goal

Build an open-source, offline-first voice assistant for astronaut training and analog missions. The central question is whether natural, interruptible speech helps a crew complete a hands-busy task without losing its place or mistaking spoken confidence for verified information. Start with one fictional payload checkout, read-only simulated telemetry, and a simulated handoff to ground.

The design combines Sesame's conversational timing with Clarissa's explicit procedure navigation. The speech model can shape delivery, but cannot decide what a crew member has completed or what the vehicle should do.

## What Sesame published

| Layer | Verified public disclosure | Implication for this project |
| --- | --- | --- |
| Speech generation | CSM uses interleaved text and audio context. A Llama-style backbone predicts the first residual-vector-quantized audio codebook per frame. A smaller autoregressive decoder fills the remaining codebooks, and Mimi reconstructs speech. Public CSM-1B is a base audio generator, not a text generator. A fine-tuned variant powered the original interactive demo ([Sesame technical write-up](https://www.sesame.com/journal/crossing-the-uncanny-valley-of-voice), [CSM-1B model card](https://huggingface.co/sesame/csm-1b), [CSM repository](https://github.com/SesameAILabs/csm)). | Evaluate CSM as replaceable synthesis, not as the agent. Compare it against a simpler local voice using the same verified scripts. |
| Turn-taking | Sesame's TurnBench evaluates end-of-turn and interruption detection using recall, false-positive rate, and latency. The approximately 30-hour benchmark is studio-recorded and dyadic, so it does not establish performance in a multi-speaker cabin ([TurnBench article](https://www.sesame.com/journal/turnbench), [TurnBench code and datasets](https://github.com/SesameAILabs/turnbench)). | Score pause handling and barge-in separately from speech quality. Add consented recordings with overlap, radio-like audio, fan noise, and echo, or use appropriately licensed fixtures. |
| Retrieval and agentic work | Sesame reports parallel searches while speaking, then incorporation of results as they arrive. Its October update reports per-agent computer access, tool use, agent coordination, and custom MCP connections. These are product disclosures, not a release of the production dialogue model, orchestration internals, or tool-isolation design ([May 2026 update](https://www.sesame.com/journal/voice-your-curiosity), [October 2026 update](https://www.sesame.com/journal/a-new-form-of-eyewear)). | Allow an early acknowledgment while retrieval runs, but only speak operational facts after verification. Never improvise a value or revise a spoken instruction mid-sentence. |
| Memory | Sesame describes character-specific memory shared across voice and text, plus an incognito mode that does not save new context ([May 2026 update](https://www.sesame.com/journal/voice-your-curiosity)). | Separate shared mission state, explicitly saved notes, and ephemeral speech. Keep raw audio out of routine persistence by default. |

## Spaceflight research that shapes the design

- **Clarissa:** NASA's experimental spoken procedure browser was tested aboard the ISS. It supported hands-free navigation, a parallel visual interface, and challenge-and-verify behavior for important steps. This is the closest design precedent for the first release ([NASA technical report](https://ntrs.nasa.gov/citations/20050009949), [ISS test account](https://currents.ucsc.edu/05-06/07-11/clarissa.asp)).
- **Callisto:** The uncrewed Artemis I technology demonstration included Alexa and Webex. Amazon describes local voice handling for selected telemetry and cabin queries, with a separate ground route for requests that could not be answered locally. This is precedent for local lookup, not evidence of a flight-approved general-purpose agent ([NASA Callisto overview](https://www.nasa.gov/missions/callisto-technology-demonstration-to-fly-aboard-orion-for-artemis-i/), [Amazon implementation account](https://developer.amazon.com/en-US/blogs/alexa/alexa-skills-kit/2022/12/amazon-alexa-overcame-limited-internet-connectivity-space-artemis-2022)).
- **Communication delay:** NASA's HERA analog exercised delays of up to five minutes each way. NASA's broader review highlights gaps in realistic mission-critical studies and calls for context-specific asynchronous collaboration tools. NASA's delay/disruption-tolerant networking work is a reference for store-and-forward delivery, not a protocol implementation requirement for this prototype ([HERA example](https://www.nasa.gov/humans-in-space/houston-do-you-copy-hera-crew-navigates-communication-delays/), [NASA evidence review](https://ntrs.nasa.gov/citations/20250003885), [NASA DTN overview](https://www.nasa.gov/communicating-with-missions/delay-disruption-tolerant-networking/)).
- **Human factors and assurance:** Any flight-related effort would be a separate, mission-led program with applicable human rating, safety, software assurance, and human-in-the-loop evaluation. The lab release does not claim compliance. Relevant starting references are [NASA-STD-3001 Volume 2](https://standards.nasa.gov/standard/NASA/NASA-STD-3001_VOL_2), [NASA-STD-8739.8](https://standards.nasa.gov/standard/nasa/nasa-std-87398), and [NASA human-rating guidance](https://www.nasa.gov/human-rating-guidance/).

## Proposed architecture

```text
Crew headset or text interface
  -> Local session controller: push-to-talk, turn detection, stop/mute
  -> Intent router: direct controls and constrained LLM interpretation
     -> Versioned procedure state machine
     -> Read-only simulated telemetry adapter
     -> Local reference search and cited answer drafting
     -> Crew-approved handoff queue -> simulated ground link
  -> Validated text or structured result -> crew display and local TTS

Separate experiment: optional full-duplex speech models, no procedure writes.
```

- **Procedures:** A deterministic state machine owns the procedure revision, current step, allowed branches, explicit confirmations, pause/resume, and persisted progress. Display stable procedure and step IDs. Read step text verbatim. A repeat or interruption must never count as confirmation.
- **Telemetry:** Use typed values with units, sample time, source, and freshness policy. Render stale, missing, and unknown states explicitly. Do not put raw LLM prose in charge of numbers or units. Start with a fictional simulator feed only.
- **Authority:** Acknowledge requests without marking success. Distinguish `drafted`, `queued`, `delivered`, and `acknowledged`. Require crew review before queueing a draft in the simulator. Route explicit stop/mute independently of the LLM and preserve a text interface when audio or inference fails. Assistant audio yields to simulated crew communications and alarms.
- **Voice stack:** Start with Pipecat, local speech recognition, and a replaceable local synthesizer. Compare push-to-talk with a natural turn-taking mode, using Smart Turn as one candidate for end-of-turn detection and testing interruption separately. The [Pipecat Smart Turn repository](https://github.com/pipecat-ai/Smart-Turn) and [Arm offline voice guide for DGX Spark](https://learn.arm.com/learning-paths/laptops-and-desktops/dgx_spark_voicechatbot) are starting points, not benchmarks for this hardware.
- **Research lane:** Compare [PersonaPlex](https://research.nvidia.com/labs/adlr/personaplex/) for simultaneous listening/speaking and [MoshiRAG](https://arxiv.org/html/2604.12928) for asynchronous retrieval during full-duplex conversation. Do not let either own procedure state or synthesize unverified telemetry. Compare CSM against the same scripted synthesis baseline before considering it for default use.

## Home lab allocation

The user reported three DGX Sparks, two Mac minis, and four Raspberry Pi 5 boards with Hailo accelerators. The following roles are proposals, not verified machine configuration:

| Node | Initial role |
| --- | --- |
| Spark 1 | Host the first complete local demo on one node. If an LLM server is needed, use NVIDIA's [single-device vLLM playbook](https://build.nvidia.com/playbooks/vllm) as a starting point. |
| Spark 2 | Run isolated PersonaPlex/MoshiRAG comparisons. |
| Spark 3 | Replay missed cases, test concurrent sessions, and exercise recovery once the baseline works. |
| Mac minis | Crew display and simulated Mission Control. |
| Raspberry Pi 5s | Start with one optional remote audio endpoint. Leave Hailo off the critical path until a measured need justifies it. |

Open questions: exact Mac chip/RAM, exact Hailo model, headset/audio hardware, chosen local reasoning and TTS models, and availability of analog crew participants or representative audio. None blocks the text-first simulator.

## Build sequence and evaluation

1. **Text-first simulator.** Write a short fictional payload checkout and a small simulator feed. Implement versioned procedure state, explicit confirmation, pause/resume, and deterministic reading of synthetic telemetry. Test missing, stale, and current data. Add a local audit trail without persisting raw audio.
2. **Offline voice baseline.** Add a close-talk headset, push-to-talk, local recognition, and local synthesis. Keep all text controls. Verify immediate stop/mute does not depend on model availability and that interruption does not change the procedure.
3. **Ground-link simulation.** Add crew review of handoff drafts, a persistent queue, delays/dropouts, and an explicit simulated ground acknowledgment. Exercise restart and offline completion. A send attempt is not proof of delivery.
4. **Compare interaction modes.** Replay the same task with screen only, push-to-talk, and natural turn-taking. Record task completion, missed/repeated steps, value/unit errors, false turn ends, false interruptions, and stop-to-silence latency. Include pauses, corrections, overlap, fan/radio-like noise, stale/missing telemetry, restart, and disconnected ground. Keep a quiet baseline and report test conditions with the results.
5. **Package an analog release.** Ship the fictional scenario, procedure schema, simulator, test fixtures, deployment instructions, evaluated failure modes, and clear scope limits. Optionally use NASA's [Open MCT](https://nasa.github.io/openmct/docs/about-open-mct/) for simulator telemetry visualization rather than building a custom dashboard first.

### Required regression cases

| Scenario | Expected result |
| --- | --- |
| An unrelated speaker says “done,” the operator pauses, or playback echoes into the mic. | No unconfirmed procedure advance. |
| The operator interrupts a step and asks to resume. | Playback stops; resume returns to the same unconfirmed step. |
| A sample is stale or missing. | Status is explicit; an old reading is never presented as current. |
| The ground link is down or acknowledgment has not been received. | The queue is accurately reported; the system does not claim delivery or acknowledgment. Onboard procedure access continues. |
| A voice/model service is unavailable or the assistant restarts. | Text controls remain usable; confirmed progress is recovered without replaying a transition. |

These are prototype test expectations, not achieved results, statistical reliability claims, or flight acceptance criteria.

## Open-source release considerations

Choose the project code license before publication and keep a separate inventory for code, weights, datasets, audio, and attribution. CSM-1B is labeled Apache 2.0; TurnBench code is MIT but its datasets have separate noncommercial terms and prohibit voice cloning. PersonaPlex uses MIT for code and the NVIDIA Open Model License for weights. MoshiRAG lists MIT for Python/client code, Apache for its Rust backend, and CC BY 4.0 for its model weights. Recheck upstream terms at the pinned revisions before any redistribution; do not bundle TurnBench data or real crew audio by default ([CSM model card](https://huggingface.co/sesame/csm-1b), [TurnBench license notes](https://github.com/SesameAILabs/turnbench), [NVIDIA PersonaPlex](https://research.nvidia.com/labs/adlr/personaplex/), [MoshiRAG repository](https://github.com/kyutai-labs/moshi-rag)).
