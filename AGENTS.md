# Agent handoff: Choana

Read [README.md](README.md), [docs/architecture.md](docs/architecture.md), and the latest entry in [docs/lab-notebook.md](docs/lab-notebook.md) before making changes. [docs/research-plan.md](docs/research-plan.md) is the original research baseline.

## Scope and boundaries (unchanged from the baseline)

- This is a training and analog-research prototype that uses fictional procedures and simulated telemetry. Never connect to live spacecraft, flight computers, actuators, or safety systems.
- The language model interprets and drafts. It is never the authority on checklist state, completion, telemetry, or message delivery; those belong to the deterministic mission core (L0).
- Keep a usable text interface and a STOP/MUTE path that does not depend on the LLM. The basic checklist must never need a network connection or a working LLM.
- Full-duplex speech models stay out of the procedure path, and only call L0 through its tools. Do not expand agent privileges or send real messages without explicit authorization.
- Keep confirmed facts, design recommendations, and open choices distinct. Never present the work as flight-ready, certified, or NASA-endorsed.

## Current state (2026-11-20)

- **The voice loop works end to end across two Sparks.** The LLM runs on `jspark1`; streaming ASR and TTS run on `jspark2`, reached over the direct link at `10.10.12.2`. Median server-side voice-to-voice latency is 650 ms (p90 746 ms). `evals/m0_smoke.yaml` passes 4/4, and `scripts/webrtc_smoke.py` passes 10/10.
- **TTS streams frame by frame** (`speech_server/magpie_stream.py`), with ~130 ms to first audio. Its key parameter, 24 frames of decoder left context, was measured; see the lab notebook.
- **The Choana gateway (`python -m choana.server`) serves the web UI and WebRTC sessions.** The client contract is in `docs/interface.md`. STOP is a client message handled by the pipeline, not the LLM.
- **Milestone 1 is built: the mission core's first domain is simulated crew health** (`src/choana/core/`, design in `docs/health-module.md`). It covers vitals with freshness and fault handling, the symptom intake, escalations, verified readouts with provenance, the audit log, a deterministic simulator, a text UI and MCP tools. 39 regression tests pin its safety properties. It is **not yet connected to the voice layer**; until Milestone 2 the system prompt still tells the model it has no verified data.
- Health scope: simulated data and fictional ranges only. The core records, reads back, flags and summarizes for a human clinician. Nothing diagnoses or recommends treatment, and no model-facing tool can acknowledge, edit or delete.
- First live browser sessions happened on 2026-11-20 and found F13–F16 (see the lab notebook): no audio, duplicate transcript lines, mismatched voice names, and 3 s turn ends on hesitant speech. All are fixed.

## Environment

- Cluster: `jspark1/2/3.echo-tint.ts.net` (Tailscale). Use the full hostnames: only those are in `~/.ssh/known_hosts` on the Mac. Node-to-node SSH over the direct-link IPs is not trusted; don't change that.
- Code is edited on the Mac and synced with `rsync -az --exclude .git --exclude .venv --exclude __pycache__ --exclude logs --exclude web/node_modules ./ <host>:choana/`. The repo lives in `~/choana` on jspark1 (venv `.venv`; `.env` points ASR/TTS at jspark2) and on jspark2 (speech containers only). `uv` is not installed; use the venv's pip.
- Model services: `docker compose -f deploy/spark/compose.yaml --profile llm up -d` on jspark1 and `--profile speech` on jspark2. Speech code is mounted into the containers, so after a change run `docker restart choana-asr choana-tts` on jspark2. Rebuild only when the Dockerfile changes.
- Gateway and bot: `scripts/bot.sh start [gateway|eval|webrtc] | stop | status | logs` on jspark1. `eval` and `gateway` both use port 7860, so run one at a time. Don't use `pkill -f choana...` over SSH; it kills your own command.
- Web UI: Node.js exists only on the Mac. Run `scripts/build_web.sh jspark1.echo-tint.ts.net` to build and sync `web/dist`.
- Live use: `ssh -L 7860:localhost:7860 jspark1.echo-tint.ts.net`, then open http://localhost:7860.
- Mission core: `python -m choana.core [--scenario hypoxia --warmup 25m]` (text UI), `python -m choana.core.mcp_server [--scenario fever]` (MCP, stdio). Neither needs a GPU, a network or a model.
- Tests on jspark1: `.venv/bin/python -m pytest -q`; `scripts/webrtc_smoke.py --wav tests/fixtures/question_mars.wav` (gateway running); eval: `scripts/bot.sh start eval && .venv/bin/pipecat eval run evals/m0_smoke.yaml -v`.

## Where to pick up

1. **Milestone 2: connect the voice layer to L0.** Register the MCP tools with the Pipecat LLM service. Route `verified_utterance` text to TTS verbatim, bypassing the LLM's own text, and send it to clients as `choana-readout` with the VERIFIED style. Add an audible earcon for readouts. Add an output guard that blocks digits-plus-unit in LLM speech while the profile is active. Bind the operator to the session, and require a stronger check (speaker verification later) before a voice "yes" confirms an intake.
2. A crew-health panel in the web UI: live vitals, status chips, escalations.
3. Turn-taking: vocative-only turns (F11), an immediate end of turn when push-to-talk is released, and tuning `CHOANA_TURN_STOP_SECS` (F16) with hesitant-speech scenarios.
4. Move the eval judge to a different model on jspark3 (F9).
5. Open questions in `docs/health-module.md`: encryption at rest and retention; whether a long dropout of a critical sensor should escalate; clinician review of the ranges.
6. The second L0 domain: a versioned fictional procedure checklist.

Update this file and the lab notebook as work proceeds: record what ran, the commands used, observed results, and the next unfinished step.
