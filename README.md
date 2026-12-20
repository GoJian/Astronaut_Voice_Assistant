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
| 0 | Local voice loop with per-turn latency measurement, a web UI, and a documented client interface | **working**, used live (median ~700–750 ms end of speech → reply with the mission core connected) |
| 1 | Mission core, first domain: simulated crew health (vitals with freshness, symptom intake, escalations, verified readouts), text UI, MCP tools, tests | **built**, text-first ([docs/health-module.md](docs/health-module.md)) |
| 2 | Connect L1 to L0: tool calls, verified readouts spoken verbatim with an earcon, output guard, crew-health panel | **built** (first live sessions pending) |
| 3 | Deliberation layer and a simulated ground link with delay | planned |
| 4 | Research lane: full-duplex speech models and CSM fine-tuning | planned |
| 5 | Evaluation suite: interruptions, overlapping talk, noise, adversarial barge-in | planned |

## Milestone 0 stack

| Role | Component | Where |
|---|---|---|
| Orchestration | [Pipecat](https://github.com/pipecat-ai/pipecat) 1.16, SmallWebRTC transport | host venv |
| Voice activity / end of turn | Silero VAD + Smart Turn v3 (Pipecat default) | host venv |
| Speech recognition | `nvidia/nemotron-speech-streaming-en-0.6b`, cache-aware streaming (160 ms chunks); optional per session: `mistralai/Voxtral-Mini-4B-Realtime-2602` on vLLM (13 languages, ~0.7 s slower to finish, lab F36) | `choana-asr` container; `choana-voxtral` on jspark3 |
| Language model | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` on vLLM 0.27.1, DSpark speculative decoding, reasoning off by default (switchable per session, lab F34); optional per session: Nemotron 3.5 Super 120B-A12B, Qwen3.8 Flash-Next 125B-A6B, Gemma 4 26B-A4B (lab F37) | `choana-llm` container; `choana-llm-super` (jspark2), `choana-llm-qwen-flash` (jspark3), `choana-llm-gemma4` (jspark1) |
| Speech synthesis | `nvidia/magpie_tts_multilingual_357m`, frame-level streaming (~130 ms to first audio) | `choana-tts` container |

### Run it

Model services, split across two Sparks so the LLM and TTS don't compete for a GPU (see [docs/lab-notebook.md](docs/lab-notebook.md), F8):

```bash
jspark1$ docker compose -f deploy/spark/compose.yaml --profile llm up -d      # LLM, ~2–5 min to load
jspark2$ docker compose -f deploy/spark/compose.yaml --profile speech up -d   # ASR + TTS
# (one node: --profile llm --profile speech)
```

Gateway and web UI on jspark1 (`.env` points it at the speech node):

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
printf "CHOANA_ASR_URL=ws://10.10.12.2:8080\nCHOANA_TTS_URL=http://10.10.12.2:8001\n" > .env
scripts/bot.sh start gateway               # serves web/dist (build it on a machine with Node: scripts/build_web.sh <spark>)
```

From any device on the tailnet, open **https://jspark1.echo-tint.ts.net**. Tailscale serves the gateway over HTTPS (`sudo tailscale serve --bg 7860` on the Spark), and browsers grant microphone access only to localhost or HTTPS pages. Without Tailscale serve, use an SSH tunnel:

```bash
ssh -L 7860:localhost:7860 jspark1.echo-tint.ts.net
open http://localhost:7860
```

### Mission core (no GPU, network or model needed)

```bash
python -m choana.core --scenario hypoxia --warmup 25m   # text UI on simulated crew vitals; type help
python -m choana.core.mcp_server --scenario fever        # the same core as MCP tools (stdio)
```

Simulated data and fictional reference ranges: not a diagnosis and not medical advice. See [docs/health-module.md](docs/health-module.md).

Checks: `pytest -q` (unit), `scripts/webrtc_smoke.py --wav <question.wav>` (the full client contract over WebRTC), and `scripts/bot.sh start eval && pipecat eval run evals/m0_smoke.yaml -v` (spoken scenarios). Per-turn latency is appended to `logs/latency.jsonl` and shown live in the UI; see [docs/lab-notebook.md](docs/lab-notebook.md) for results and [docs/interface.md](docs/interface.md) for the client contract.

## Repository layout

```
src/choana/core/    L0 mission core: crew-health module, simulator, text UI, MCP server
src/choana/voice/   L1 conversation layer (Pipecat pipeline, STT/TTS clients, latency observer)
src/choana/server/  Choana gateway: web UI, WebRTC signaling, service status
web/                web client (TypeScript, Vite, Pipecat client SDK)
speech_server/      streaming ASR and TTS servers that run in the NeMo container
evals/              spoken scenarios for the Pipecat eval harness
deploy/spark/       Docker Compose for the model services
docs/               architecture, research plan, lab notebook
tests/              unit tests
```

## License

Code: Apache-2.0 (see [LICENSE](LICENSE)). Model weights are not redistributed and keep their own licenses; see [NOTICE](NOTICE).
