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
- **Milestones 1 and 2 are built.** The mission core's first domain is simulated crew health (`src/choana/core/`, `docs/health-module.md`). The voice layer calls its tools through `src/choana/voice/core_bridge.py`: readouts are spoken verbatim with an earcon and shown as VERIFIED, an output guard blocks health values in model text, intake answers must come from the crew member's own words, and open escalations are announced. The core asks the intake questions itself, every user message is screened for red-flag phrases, and a second guard blocks claims that something was logged or sent. The web UI has a crew-health panel. 203 tests pass; `webrtc_smoke.py` passes 14/14; `scripts/health_dialog.py` runs the chest-pain and stomach dialogs correctly.
- Profile 0.2 has devices: the wearable streams continuously; blood pressure is measured on request (`measure_vital`, panel Measure button) and read out when it completes. The panel shows each vital's history. On jspark1 the health record persists in `~/choana/data/health.sqlite` (`CHOANA_HEALTH_DB` in `.env`).
- Profile 0.3 (lab F32): red-flag check words make the core ask its own yes/no question (the net for ASR dropping "can't"); the core asks about the related red flag after a vital escalation; several symptoms are queued; intake answers are parsed from the crew member's own words; "no" at the read-back corrects instead of cancelling; stale intakes are set aside. Replay dialogs against a second gateway (`CHOANA_HEALTH_DB=:memory: python -m choana.server --port 7861`), not the live one, so the persisted record stays clean.
- Model reasoning is off by default (lab F34/F35: first reply ~450 ms off, ~1.6 s median on; after the F35 fixes off gets 49/51 benchmark actions right, on 51/51). An intake starts only when the crew member's own words agree or ask (`crew_agreed_to_log`). The portal's Settings can turn it on per session; `scripts/reasoning_bench.py` measures both modes against vLLM.
- A second speech recognizer can be chosen per session (lab F36): Voxtral Mini 4B Realtime runs in vLLM on jspark3 (`--profile voxtral`, port 8002, bound to the direct link 10.10.13.2), enabled by `CHOANA_VOXTRAL_URL` in jspark1's `.env`. Nemotron stays the default: on synthetic speech it is more accurate and finishes in ~20 ms against ~0.74 s. `scripts/asr_compare.py` scores recognizers on a folder of WAVs; real recordings of hesitant speech are still needed. Open: the model states made-up values (blocked by the guard) about half the time when the session's generated greeting was a bare "How can I help you today?" (F36); fixing the greeting is the next step.
- Three more language models can be chosen per session (lab F37): Nemotron 3.5 Super on jspark2 (`--profile super`, 10.10.12.2:8000), Qwen3.8 Flash-Next on jspark3 (`--profile qwen-flash`, 10.10.13.2:8003, community vLLM image pinned by digest, approved by the user) and Gemma 4 26B-A4B on jspark1 (`--profile gemma4`, 127.0.0.1:8004), enabled by `CHOANA_LLM_*_URL` in jspark1's `.env`. On the action benchmark all three beat Lightning (55–57/57 against 52/57) at a similar first-reply time. Lightning stays the default until live sessions agree. On jspark3, start Flash-Next before Voxtral: its loading peak (118 GB) once got Voxtral killed. The direct links are a full mesh (10.10.12.x, 10.10.13.x, 10.10.23.x).
- Health scope: simulated data and fictional ranges only. The core records, reads back, flags and summarizes for a human clinician. Nothing diagnoses or recommends treatment, and no model-facing tool can acknowledge, edit or delete.
- **The user tests the live gateway in their browser.** Check `GET /api/status` for active sessions before restarting the gateway, and say so when a restart is needed.
- First live browser sessions happened on 2026-11-20 and found F13–F16 (see the lab notebook): no audio, duplicate transcript lines, mismatched voice names, and 3 s turn ends on hesitant speech. All are fixed.

## Environment

- Cluster: `jspark1/2/3.echo-tint.ts.net` (Tailscale). Use the full hostnames: only those are in `~/.ssh/known_hosts` on the Mac. Node-to-node SSH over the direct-link IPs is not trusted; don't change that.
- Code is edited on the Mac and synced with `rsync -az --exclude .git --exclude .venv --exclude __pycache__ --exclude logs --exclude web/node_modules ./ <host>:choana/`. The repo lives in `~/choana` on jspark1 (venv `.venv`; `.env` points ASR/TTS at jspark2) and on jspark2 (speech containers only). `uv` is not installed; use the venv's pip.
- Model services: `docker compose -f deploy/spark/compose.yaml --profile llm up -d` on jspark1 and `--profile speech` on jspark2. Speech code is mounted into the containers, so after a change run `docker restart choana-asr choana-tts` on jspark2. Rebuild only when the Dockerfile changes.
- Gateway and bot: `scripts/bot.sh start [gateway|eval|webrtc] | stop | status | logs` on jspark1. `eval` and `gateway` both use port 7860, so run one at a time. Don't use `pkill -f choana...` over SSH; it kills your own command.
- Web UI: Node.js exists only on the Mac. Run `scripts/build_web.sh jspark1.echo-tint.ts.net` to build and sync `web/dist`.
- Live use: https://jspark1.echo-tint.ts.net from any tailnet device. Tailscale serve proxies to `127.0.0.1:7860`; it was set up on 2026-11-20 at the user's request, and the tailnet is the user's own devices only. Fallback: `ssh -L 7860:localhost:7860 jspark1.echo-tint.ts.net`, then http://localhost:7860. Never use `tailscale funnel`. `webrtc_smoke.py --url https://jspark1.echo-tint.ts.net` tests the HTTPS path (14/14 on 2026-11-20).
- Mission core: `python -m choana.core [--scenario hypoxia --warmup 25m]` (text UI), `python -m choana.core.mcp_server [--scenario fever]` (MCP, stdio). Neither needs a GPU, a network or a model.
- Tests on jspark1: `.venv/bin/python -m pytest -q`; `scripts/webrtc_smoke.py --wav tests/fixtures/question_mars.wav` (gateway running); eval: `scripts/bot.sh start eval && .venv/bin/pipecat eval run evals/m0_smoke.yaml -v`.

## Where to pick up

1. **Live sessions with Milestone 2.** Look for intake answers that are refused wrongly, guard false positives (`choana-guard`), and whether the earcon is noticed. Test red-flag symptoms by voice (chest pain): the escalation should be immediate.
2. **Latency with tools (F21):** the first LLM token now arrives at ~550 ms, not ~375 ms. Measure whether vLLM's tool parser holds back tokens, and try streaming the tool decision or a cheaper path for turns with no tools.
3. **Acknowledging from the UI:** the crew medical officer can acknowledge only in the text UI (`python -m choana.core`), which has its own in-memory core. A shared store, or a CMO view with a real role check, is needed before the panel can acknowledge.
4. Turn-taking: vocative-only turns (F11), an immediate end of turn when push-to-talk is released, and tuning `CHOANA_TURN_STOP_SECS` (F16).
5. Move the eval judge to jspark3 (F9), and add spoken health scenarios to `evals/`.
6. Open questions in `docs/health-module.md`: encryption at rest and retention; escalating long sensor dropouts; clinician review of the ranges; speaker verification before a voice "yes" counts.
7. The second L0 domain: a versioned fictional procedure checklist.

Update this file and the lab notebook as work proceeds: record what ran, the commands used, observed results, and the next unfinished step.
