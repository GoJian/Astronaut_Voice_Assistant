# Choana

**Choana** (*KOH-uh-nuh*) is an open-source, fully local conversational voice agent for people who operate machines in high-stakes, hands-busy, or confined settings: astronauts first, and anyone else who needs to talk to a system while their hands and eyes are busy.

The name comes from the *choanae*, the openings where the nasal passages meet the throat. They are part of the vocal tract that shapes the resonance of a voice, and literally a passage between two spaces. That is the job here: a voice layer between a person and a machine.

> **Status: research prototype.** Choana is not flight software. It is not certified, qualified, or endorsed by NASA or any other agency, and it must not be connected to real vehicles, actuators, or safety systems. Its scenarios use fictional procedures and simulated telemetry.

## The idea in one paragraph

Natural voice assistants such as Sesame's are fluid enough to talk to all day, but a fluent voice that sounds sure of itself is dangerous when it gets a number, a step, or a confirmation wrong. Choana separates **talking** from **knowing**. A fast conversation layer handles turn-taking, interruptions, and small talk. A deterministic **mission core**, with no machine learning in it, owns procedure state, telemetry, and message delivery. Operational facts reach the listener only as template-rendered *verified readouts* from the core, never as text the language model generated. The research question is whether this keeps the ease of natural conversation while removing confident-sounding errors.

See [docs/architecture.md](docs/architecture.md) for the design and [docs/research-plan.md](docs/research-plan.md) for the background research.

## Architecture at a glance

```
 Headset / browser ──WebRTC──▶ L1 CONVERSATION (one Spark, latency-critical)
                               VAD → Smart Turn → streaming ASR → fast LLM → TTS
                                     │ typed tool calls        ▲ verified readouts
                                     ▼                         │
                               L0 MISSION CORE (deterministic, no ML)
                               procedures · telemetry · handoff queue · audit · STOP
                                     │ async jobs
                                     ▼
                               L2 DELIBERATION (second Spark)
                               larger LLM · retrieval over manuals · cited drafts
```

## Milestones

| # | Milestone | Status |
|---|---|---|
| 0 | Local voice loop on one DGX Spark, with per-turn latency measurement | **in progress** |
| 1 | Mission core: one fictional procedure, simulated telemetry, text UI, tests | planned |
| 2 | Connect L1 to L0: tool calls and verified readouts | planned |
| 3 | Deliberation layer and a simulated ground link with delay | planned |
| 4 | Research lane: full-duplex speech models and CSM fine-tuning | planned |
| 5 | Evaluation suite: interruptions, overlapping talk, noise, adversarial barge-in | planned |

## Milestone 0 stack

| Role | Component | Where |
|---|---|---|
| Orchestration | [Pipecat](https://github.com/pipecat-ai/pipecat) 1.16, SmallWebRTC transport | host venv |
| Voice activity / end of turn | Silero VAD + Smart Turn v3 (Pipecat default) | host venv |
| Speech recognition | `nvidia/nemotron-speech-streaming-en-0.6b`, cache-aware streaming (160 ms chunks) | `choana-asr` container |
| Language model | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` on vLLM 0.27.1, DSpark speculative decoding, reasoning off | `choana-llm` container |
| Speech synthesis | `nvidia/magpie_tts_multilingual_357m`, chunked streaming | `choana-tts` container |

### Run it (DGX Spark)

```bash
# On the Spark, from the repo root
docker compose -f deploy/spark/compose.yaml up -d --build   # LLM takes ~5 min to load
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m choana.voice.bot -t webrtc

# On your laptop: browsers grant the microphone only to localhost or HTTPS pages
ssh -L 7860:localhost:7860 <spark-host>
open http://localhost:7860/client
```

Per-turn latency is appended to `logs/latency.jsonl`; see [docs/lab-notebook.md](docs/lab-notebook.md) for measured results.

## Repository layout

```
src/choana/voice/   L1 conversation layer (Pipecat bot, STT/TTS clients, latency observer)
speech_server/      ASR and TTS servers that run in the NeMo container
deploy/spark/       Docker Compose for the model services
docs/               architecture, research plan, lab notebook
tests/              unit tests
```

## License

Code: Apache-2.0 (see [LICENSE](LICENSE)). Model weights are not redistributed and keep their own licenses; see [NOTICE](NOTICE).
