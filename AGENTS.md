# Agent handoff: Choana

Read [README.md](README.md), [docs/architecture.md](docs/architecture.md), and the latest entry in [docs/lab-notebook.md](docs/lab-notebook.md) before making changes. [docs/research-plan.md](docs/research-plan.md) is the original research baseline.

## Scope and boundaries (unchanged from the baseline)

- This is a training and analog-research prototype that uses fictional procedures and simulated telemetry. Never connect to live spacecraft, flight computers, actuators, or safety systems.
- The language model interprets and drafts. It is never the authority on checklist state, completion, telemetry, or message delivery; those belong to the deterministic mission core (L0).
- Keep a usable text interface and a STOP/MUTE path that does not depend on the LLM. The basic checklist must never need a network connection or a working LLM.
- Full-duplex speech models stay out of the procedure path, and only call L0 through its tools. Do not expand agent privileges or send real messages without explicit authorization.
- Keep confirmed facts, design recommendations, and open choices distinct. Never present the work as flight-ready, certified, or NASA-endorsed.

## Current state (2026-11-19)

- **Milestone 0 (voice loop) works end to end on `jspark1`.** Streaming ASR → Nemotron 3.5 Lightning → Magpie TTS, over Pipecat 1.16. The `evals/m0_smoke.yaml` scenario passes 4/4 in the last two runs. Median server-side voice-to-voice latency is 1.36 s; TTS is about 70% of it. See the lab notebook.
- No mission core yet; the system prompt tells the model it has no verified data.
- Not yet tested with a live human over WebRTC from another machine.

## Environment

- Cluster: `jspark1/2/3.echo-tint.ts.net` (Tailscale). Use the full hostnames: only those are in `~/.ssh/known_hosts` on the Mac. All three are DGX Spark (GB10, 121 GB); only `jspark1` is used so far.
- The repo is edited on the Mac and synced with `rsync -az --exclude .git --exclude .venv --exclude __pycache__ --exclude logs ./ jspark1.echo-tint.ts.net:choana/`. On the Spark it lives in `~/choana`, with its venv at `~/choana/.venv`. `uv` is not installed; use the venv's pip.
- Model services: `docker compose -f deploy/spark/compose.yaml up -d` (LLM :8000, ASR :8080, TTS :8001). Speech code is mounted into the containers, so after a code change run `docker restart choana-asr choana-tts`; rebuild only when the Dockerfile changes. The LLM takes about 2 minutes to start with a warm compile cache.
- Bot: `scripts/bot.sh start [webrtc|eval] | stop | status | logs`. Do not use `pkill -f choana...` over SSH: it matches and kills your own SSH command.
- Live test: on the Spark, `scripts/bot.sh start webrtc`; on the Mac, `ssh -L 7860:localhost:7860 jspark1.echo-tint.ts.net`, then open http://localhost:7860/client.
- Tests: `.venv/bin/python -m pytest -q` on the Spark (the Mac has no pytest). Eval: `scripts/bot.sh start eval && .venv/bin/pipecat eval run evals/m0_smoke.yaml -v`.

## Where to pick up

1. Reduce TTS time to first audio (see lab notebook, "Next steps", item 1). Measure every change with the eval harness and `logs/latency.jsonl`, and record it in the lab notebook.
2. Run a live WebRTC session from the Mac and measure client-side latency.
3. Add an independent STOP/MUTE path.
4. Milestone 1: the mission core (L0), text-first: one versioned fictional procedure, a state machine, synthetic telemetry with freshness, regression tests for stale data and unauthorized transitions, and an MCP tool surface.

Update this file and the lab notebook as work proceeds: record what ran, the commands used, observed results, and the next unfinished step.
