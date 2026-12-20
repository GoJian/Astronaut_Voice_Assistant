# Choana client interface

Every Choana client (the web UI in `web/` now, native apps later) talks to the **Choana gateway** (`python -m choana.server`) through one contract:

1. **HTTP** for signaling, status, and configuration.
2. **WebRTC** for audio in both directions, and for a data channel carrying [RTVI](https://docs.pipecat.ai/client/introduction) messages (protocol 2.3.0, label `rtvi-ai`).

Pipecat publishes RTVI client SDKs for the web (`@pipecat-ai/client-js` with `@pipecat-ai/small-webrtc-transport`), iOS, Android, and React Native, so a native app can reuse the same transport and add Choana's messages below.

`scripts/webrtc_smoke.py` exercises this whole contract from Python with no browser. Run it after any change to the gateway or the bot.

## HTTP

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/offer` | WebRTC offer. Body `{sdp, type, pc_id?, restart_pc?, request_data?}` returns `{sdp, type, pc_id}`. A new `pc_id` starts a voice session. `request_data` may hold `{voice, greet, reasoning, asr, llm}`; `reasoning: true` turns model reasoning on (default off); `asr` picks the speech recognizer for the session, `nemotron` (default) or `voxtral` (only if the gateway has `CHOANA_VOXTRAL_URL`; lab F36); `llm` picks the language model, `lightning` (default), `super`, `qwen-flash` or `gemma4` (each only if the gateway has its `CHOANA_LLM_*_URL`; lab F37). |
| `PATCH` | `/api/offer` | Trickle ICE: `{pc_id, candidates: [{candidate, sdp_mid, sdp_mline_index}]}` |
| `GET` | `/api/status` | `{services: {llm, asr, tts, asr_voxtral?, llm_super?, llm_qwen_flash?, llm_gemma4?: {ok, ms, url}}, sessions: {active, max}, llm_model}`; the optional services only when configured |
| `GET` | `/api/config` | `{voices, voice_info, default_voice, llm_model, tts_engine, default_reasoning, asr_backends, default_asr, llm_backends, default_llm}`; `asr_backends` and `llm_backends` map the recognizers and language models this gateway offers to a label. `voice_info[name]` is `{pitch: "higher"\|"lower", f0_hz}`, measured from the voice; don't infer anything from the names. |
| `GET` | `/api/health` | Crew-health snapshot for a crew display: `{crew, profile, now, vitals: [{kind, label, unit, value, age_s, max_age_s, normal, status, device, acquisition}], devices: {id: {label, acquisition, duration_s, pending_s}}, escalations, symptoms, intake, scenario, scenarios}`. `acquisition` is `continuous` (streamed) or `on_demand` (measured when asked). `status` is `normal`, `high`, `low`, `stale`, `missing` or `fault`. Values are the core's own, formatted at the profile's precision. Simulated data. |
| `POST` | `/api/health/scenario` | `{scenario, stage}` (`beginning`, `developing` or `full`), or `{scenario, elapsed_min}`: switch the simulated scenario. Simulation control only; it cannot edit, delete or acknowledge anything. |
| `GET` | `/api/health/history?kind=heart_rate&minutes=60` | Readings of one vital, oldest first: `{readings: [{ts, value, quality, source}], normal, critical, unit, acquisition, now}`. A sensor fault has `value: null`. |
| `POST` | `/api/health/clear` | Start a new simulated record: the current one is copied to `<db>-archive-<date>-<time>.sqlite` next to the database file (an in-memory record is discarded), then the running scenario starts again. Returns `{archived_to, cleared: {readings, symptoms, escalations}, scenario, stage}`. Operator action from the panel; no model-facing tool can do it. |
| `POST` | `/api/health/measure` | `{kind}`: ask the vital's on-demand device (the blood-pressure cuff) for a measurement. Returns the verified readout; the result arrives after the device's duration and is read out in open voice sessions. |
| `GET` | `/` | the web UI (static files from `web/dist`) |

`POST /api/offer` returns **429** when `CHOANA_MAX_SESSIONS` sessions (default 2) are already active. The speech servers handle one utterance at a time, so more concurrent sessions would queue each other.

## Data channel (RTVI)

Clients send `ping…` strings about once a second as keepalive, and JSON messages of the form `{"label": "rtvi-ai", "type": …, "id": …, "data": …}`.

### Client → bot

| `type` | `data` | Effect |
|---|---|---|
| `client-ready` | `{version: "2.3.0", about: {...}}` | Required first. The bot answers `bot-ready`, then `choana-session`. |
| `send-text` | `{content, options: {run_immediately: true}}` | Typed input, answered like speech (spoken reply). |
| `client-message` | `{t: "stop"}` | **STOP.** Interrupts the bot immediately. Handled by the pipeline, not the LLM. Clients should also mute their own playback at once, since WebRTC may still hold a few hundred milliseconds of buffered audio. |
| `client-message` | `{t: "set-voice", d: {voice}}` | Switches the voice for later utterances. Confirmed with `choana-voice`. |
| `client-message` | `{t: "set-reasoning", d: {reasoning}}` | Turns model reasoning on or off from the next reply. Confirmed with `choana-reasoning`. |
| `disconnect-bot` | | Ends the session. |

### Bot → client (standard RTVI, as used by the web UI)

`bot-ready`, `user-started-speaking`, `user-stopped-speaking`, `user-transcription` (`{text, final}`), `bot-llm-started`, `bot-output` (`{text, output_type, segment_id, spoken_status}`; `output_type` is `"sentence"` for model speech and `"verified"` for a spoken readout; each segment arrives as `"new"`, then `"completed"`), `bot-started-speaking`, `bot-stopped-speaking`, `bot-interrupted`, `metrics`, `error`.

### Bot → client (Choana `server-message`s)

| `data.type` | Fields | When |
|---|---|---|
| `choana-session` | `session_id, voice, voices, llm_model, llm, llm_label, reasoning, asr, asr_label, health` | once, after `client-ready`. `health` is true when the mission core is connected. |
| `choana-latency` | `turn, user_text, vad_stop_ms, stt_final_ms, turn_end_ms, llm_first_ms, tts_first_ms, bot_speaking_ms, interrupted_before_reply, reasoning, asr, llm` | after each turn, when the bot starts speaking. Times are ms after the estimated end of the user's speech, measured on the server. |
| `choana-voice` | `voice` | after `set-voice` |
| `choana-reasoning` | `reasoning` | after `set-reasoning` |
| `choana-readout` | `provenance_id, template_id, text, values, profile_ref, ts` | each **verified readout** from the mission core, just before it is spoken (verbatim, after a two-tone earcon). Clients must render it apart from model speech; the web UI shows it as `VERIFIED`, with its provenance. |
| `choana-guard` | `blocked, matched, replacement` | the model's own text stated a health value and was replaced before it was spoken |

## Input modes

- **Hands-free:** the microphone stays open. Silero VAD plus Smart Turn decide when the user has finished.
- **Push-to-talk:** the client enables its microphone only while the talk control is held. The server sees silence otherwise, so no extra protocol is needed.
- **Text:** `send-text`. It works with the microphone muted or absent.

## Security

The gateway has no authentication and binds to `127.0.0.1`. Browsers allow microphone access only on `localhost` or HTTPS pages. Two ways in:

- **Tailscale HTTPS (set up on jspark1, 2026-11-20):** `sudo tailscale serve --bg 7860` serves https://jspark1.echo-tint.ts.net with a valid certificate, proxying to `127.0.0.1:7860`. The gateway stays bound to localhost. It is reachable only from devices on the tailnet, which holds only the owner's devices; anyone added to the tailnet could use Choana, because the gateway has no login. Check it with `tailscale serve status`; remove it with `sudo tailscale serve reset`.
- **SSH tunnel:** `ssh -L 7860:localhost:7860 <spark>`, then http://localhost:7860.

WebRTC audio flows directly between the browser and the Spark, over the LAN or the tailnet; only signaling goes through the proxy or the tunnel. Never use `tailscale funnel`, and never expose the gateway or the model services publicly.
