# Lab notebook

What ran, how it was measured, and what was observed. Numbers here are small-sample engineering measurements, not statistical claims. Each entry gives its conditions so it can be reproduced.

---

## 2026-11-19: Milestone 0, first voice loop on one DGX Spark

### Setup

- **Hardware:** `jspark1` (DGX Spark, NVIDIA GB10, 121 GB unified memory), Ubuntu 24.04.5, driver 580.178.04, Docker 29.6.2. All model services on this one node.
- **LLM:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`, vLLM 0.27.1 (`vllm/vllm-openai:v0.27.1`), DSpark speculative decoding (3 tokens), FP8 KV cache, `--gpu-memory-utilization 0.55`, reasoning off per request.
- **ASR:** `nvidia/nemotron-speech-streaming-en-0.6b`, NeMo toolkit 3.0.0 on the NGC `nemo:26.10.01` image (which no longer bundles `nemo_toolkit`; it is installed with the image's torch pinned). Right context 1 (160 ms chunks), greedy RNNT decoding.
- **TTS:** `nvidia/magpie_tts_multilingual_357m`, voice `aria`, CFG on, chunked (first chunk ≤ 32 characters).
- **Orchestration:** Pipecat 1.16.0, Silero VAD (stop 0.2 s), Smart Turn v3 (default stop strategy).
- **Commands:** `docker compose -f deploy/spark/compose.yaml up -d`, `scripts/bot.sh start eval`, `pipecat eval run evals/m0_smoke.yaml -v`, `scripts/smoke_speech.py tests/fixtures/harvard_16k.wav`.

### Component measurements

| Component | Measurement | Result |
|---|---|---|
| LLM | Time to first token, streaming, 5 short multi-turn prompts, reasoning off | 113–191 ms |
| LLM | Streamed chunks/s (speculative decoding delivers several tokens per chunk, so this is a lower bound on tokens/s) | 41–57 |
| ASR | 18.4 s Harvard sentences clip, streamed at real time, then finalized | Transcript exact apart from "Tacos a pastor" (for "al pastor"); finalize round trip **21 ms** |
| ASR | Finalize latency inside the bot, 24 turns | 18–28 ms (server) |
| TTS | Batch Magpie, standalone | ~0.3× real time + ~40 ms; "Copy that." 304–340 ms; 77-char sentence 1.5 s |
| TTS | First-chunk length and CFG sweep, same 88-char sentence, 3 runs each | see below |

| CFG | first chunk ≤ | time to first audio |
|---|---|---|
| on | 48 chars | 801–837 ms |
| on | 28 chars | 486–540 ms |
| off | 48 chars | 663–698 ms |
| off | 28 chars | 415–459 ms |

### End-to-end (Pipecat eval harness, 6 runs × 4 spoken turns, 24 turns)

User turns are synthesized by Kokoro (`am_michael`) and streamed into the bot over the eval WebSocket transport. Times are milliseconds after the estimated end of the user's speech (VAD stop time minus the VAD's 0.2 s stop window), measured **server-side** by `TurnLatencyObserver`. They exclude network, jitter buffer, and playout delay to a real listener.

| Stage reached | median | p90 | min | max |
|---|---|---|---|---|
| Final transcript | 246 | 260 | 219 | 295 |
| Turn closed (Smart Turn) | 254 | 296 | 244 | 306 |
| First LLM token | 396 | 428 | 373 | 435 |
| First TTS audio | 1358 | 1719 | 912 | 3267 |
| **Bot starts speaking** | **1361** | **1723** | **913** | **3268** |

Per-stage medians: VAD stop window 200 ms (fixed by configuration) → ASR finalize ~46 ms → end-of-turn decision ~8 ms → LLM first token ~140 ms → **TTS ~960 ms** (range 492–2878).

Scenario results by run: 1/4 and 3/4 (harness configuration errors, F5; the long list, F3), 4/4, 2/4 (mispronounced digits, F4; a judge error, F5), then 4/4 and 4/4 after the F4 fix.

### Findings

- **F1. TTS dominates latency (~70% of the median).** Magpie synthesizes a whole chunk before returning audio, so the wait grows with the length of the first chunk. The worst case (3.3 s) was a first sentence that ran up to a colon before a markdown list. The ~250 ms before the LLM starts is close to the floor set by the 200 ms VAD stop window.
- **F2. A confident wrong number, unprompted.** Asked how far away the Moon is, the LLM said "two hundred forty thousand miles… roughly thirty-eight hundred thousand kilometers": 3.8 million km, ten times too far, said fluently. This is the failure L0 verified readouts exist to prevent, and a concrete example for the paper. In later runs it gave correct figures; the error is intermittent, which is what makes it dangerous.
- **F3. The LLM ignored "no lists" once** and produced a markdown bullet list about 35 s long. Mitigations: a stronger prompt, `max_tokens=160`, and Pipecat's `MarkdownTextFilter` before TTS. Not seen again in the 16 turns after the change.
- **F4. Magpie mispronounces digits** without text normalization: "239,000" became "ten, sine". Fixed by spelling out numbers in `speech_server/chunking.py` (`num2words`), with a regression test. NeMo's WFST normalizer is not in the image.
- **F5. Eval harness pitfalls.** `text_contains` is case-sensitive (the ASR wrote "moon"), and `within_ms` covers transcribing the bot's whole spoken reply. Both were fixed in `evals/m0_smoke.yaml`. Separately, the self-hosted judge (the same model as the bot) once rejected a correct answer ("I don't have verified cabin pressure data…"). Judged pass rates are not reportable until the judge is a different model.
- **F6. Smart Turn held a 1.2 s mid-sentence pause** ("…I was wondering ⟨pause⟩ how do astronauts…") as one turn in all six runs (one latency record each, containing both halves), with Smart Turn logging `INCOMPLETE` then `COMPLETE`. That's six instances of one scripted pause, not a rate.
- **F7. Chunker bug:** a clause split landed inside a spoken number ("two hundred | and forty thousand"). Fixed by a number guard, with regression tests.

### Next steps

1. **Cut TTS time to first audio** (target: under 300 ms after the first LLM token). Options, in order: (a) frame-level streaming from Magpie (decode and send audio while generating, rather than per chunk); (b) clause-level text aggregation in Pipecat, so TTS starts before the LLM finishes a sentence; (c) compare a streaming-native TTS (Kyutai TTS, Kokoro on GPU) on the same harness.
2. **Measure at the listener's ear:** run the WebRTC client from a Mac and record client-side voice-to-voice latency, including network and playout.
3. **Independent STOP/MUTE** that bypasses the LLM, with stop-to-silence latency measured.
4. **Move the judge to a different model** (an L2 candidate on Spark 2) before reporting judged results.
5. Then Milestone 1: the deterministic mission core.

---

## 2026-11-19 (evening): streaming TTS, GPU contention, and the web interface

### Changes

1. **Frame-level streaming for Magpie** (`speech_server/magpie_stream.py`). One NeMo method, `embed_audio_tokens`, which the generation loop calls once per step with every code generated so far, is wrapped so new codec frames can be decoded in windows while generation continues. The whole sentence goes to Magpie in one call, which gives better prosody than clause chunks. Closing the request aborts generation at the next step.
2. **Early first clause** (`src/choana/voice/text_aggregation.py`). Pipecat's sentence aggregator now also releases the *first* clause of each reply once it has at least 24 characters, so TTS does not wait for the LLM to finish a long first sentence.
3. **Speech services moved to jspark2.** The LLM stays on jspark1; ASR and TTS are reached over the direct QSFP link (`10.10.12.2`, ~0.7 ms ping).
4. **Choana gateway and web UI** (`src/choana/server`, `web/`; contract in [interface.md](interface.md)).

### Measurements

**Magpie streaming, decoder context sweep.** Fixed codes (112 frames), windowed decode compared with one full decode:

| left context (frames) | right context | SNR vs full decode |
|---|---|---|
| 6 | 3 / 6 / 12 | 11.3 / 12.7 / 12.7 dB |
| 12 | 3 / 6 / 12 | 20.5 / 22.7 / 22.7 dB |
| **24** | **3** / 6 / 12 | **74.1** / 77.6 / 92.0 dB |
| 48 | 3 / 6 / 12 | 64.1 / 64.1 / 64.3 dB |

The codec decoder needs about 24 frames (~1.1 s) of left context to reproduce a full decode; with it, the streamed audio is effectively identical (64–84 dB on four test sentences). A crossfade at window boundaries made no improvement (78.4 dB without, 77.6 dB with 256 samples), so it is off. A codec decode costs ~21 ms whatever the window size (4–16 frames), so later windows are larger (8 frames).

**Streaming TTS alone** (GPU otherwise idle, four sentences of 10–150 characters): first audio **130–152 ms regardless of length**, 2.4–2.7× faster than real time, and cancellation takes effect at the next decoder step (probe: cancel set on the second emitted window; the request ended 282–303 ms after it started, with nothing generated after the cancel). Over HTTP: 129–167 ms (previously 304–860 ms, chunked).

**End-to-end, eval harness** (server-side, ms from the end of the user's speech to the bot starting to speak):

| Configuration | turns | median | p90 | max | first LLM token → audio, median |
|---|---|---|---|---|---|
| M0 baseline: one node, chunked TTS | 24 | 1361 | 1723 | 3268 | 962 |
| + frame-level streaming TTS | 8 | 796 | 1263 | 1335 | 376 |
| + early first clause | 8 | 749 | 985 | 1163 | 352 |
| **+ ASR/TTS on jspark2 (two nodes)** | 28 | **650** | **746** | **934** | 273 |

About 380 ms of the current 650 ms comes before the first LLM token: the 200 ms VAD stop window, ~20–45 ms ASR finalize, ~15–50 ms end-of-turn decision, and ~140 ms to the LLM's first token. The remaining ~270 ms covers the first clause of the reply plus ~130 ms of TTS.

### Findings

- **F8. GPU contention costs more than a network hop.** On one node, the *first* TTS request of each reply took 190–690 ms to first audio, because the LLM was still generating the rest of the reply on the same GPU; later sentences took 123–130 ms. Moving ASR/TTS to a second Spark over the direct link (~2 ms HTTP round trip) cut the p90 from 985 to 746 ms. This reverses an assumption in architecture.md ("the voice loop must not cross the network"), which has been updated.
- **F9. Self-judging is unreliable on refusals.** The judge (the same model as the bot) rejected correct "I don't have verified data" answers four times, with phrasing both negative and positive, once while its own explanation said the answer satisfied the criterion. The grounding turn now uses two deterministic regex checks (no pressure value or unit; refusal language present). LLM judging is kept only for open-ended turns until the judge runs on a different model.
- **F10. A word duplicated across a VAD split.** When the VAD split "…spacewalk, I | I was wondering" inside a weak word, the tail of "I" reached both segments and was transcribed twice. Fixed in the STT client with `dedupe_boundary` (drops a repeated boundary word when segments are under 1.5 s apart), with tests. This rare case could drop a deliberate repetition at a segment boundary.
- **F11. Vocative-only turns.** "Hey Choana… what is the tallest mountain on Mars?" with a natural pause: Smart Turn closed the turn after "Hey Choana.", the bot said "Hey there.", and the question then arrived as a barge-in and was answered. This is natural but not ideal; candidate fix: treat an utterance that is only an address term as incomplete, or answer it with a short backchannel.
- **F12. Latency observer bugs fixed** (with tests): (a) audio still draining from an interrupted reply was counted as the next turn's `tts_first`; (b) after a mid-turn pause, `stt_final` was measured from the first segment. V2V (`bot_speaking`) values recorded earlier are unaffected, but `stt_final` for the pause turn in the morning entry is from the first segment.
- **F2, again.** The model said "thirty-eight hundred thousand kilometers" for the Earth–Moon distance once more (run "stream-tts", turn 2): two occurrences so far.

### Interface verification

`scripts/webrtc_smoke.py` (a Python WebRTC client, no browser) against the gateway on jspark1, with speech on jspark2. It passed 10/10 checks in each of three runs: bot-ready, `choana-session`, spoken greeting, spoken turn (final transcript, bot output, `choana-latency` at 557–595 ms, reply audio), typed turn, **STOP → bot-stopped-speaking in 4–9 ms** (server events seen by the client; audio already buffered in WebRTC is muted locally by the UI), and a voice switch. Not yet tested: the web UI in a real browser with a person speaking, and latency at the listener's ear (the UI now measures that).

### Next steps

1. A live session in the web UI from the Mac; record the browser-measured end-of-speech → audio latency next to the server's.
2. F11 (vocative-only turns) and push-to-talk end-of-turn: on release, end the turn at once rather than waiting for the VAD and Smart Turn.
3. Move the eval judge to a different model on jspark3.
4. Milestone 1: the mission core (L0).

## 2026-11-20: first live browser session, no bot audio

- **F13. The web UI never attached the bot's audio track.** The first live session showed replies as text but played no sound. The server side was fine: a new `webrtc_smoke.py` check measured the received audio (48 kHz s16, peak about 10,000, i.e. roughly −10 dBFS). The cause was in `web/src/main.ts`: SmallWebRTC's `onTrackStarted` passes the remote track *without* a participant argument, and the handler only attached tracks with a non-local participant. It now attaches any audio track that is not marked local, calls `play()` explicitly, and if the browser blocks autoplay it says so and retries on the next click or key press.
- **Lesson:** the smoke test counted audio bytes, which silence also passes. It now also requires more than 10 frames above −40 dBFS (`greeting is audible`). 11/11 checks pass. A browser-side check is still missing; the headless client does not run the web UI's code.
- **F14. Every bot sentence was shown twice.** RTVI 2.3 sends each sentence as a `bot-output` with `spoken_status: "new"` when it is generated, then again with `"completed"` once it has been spoken, both with the same `segment_id`. The UI appended both. It now renders each `segment_id` once, dimmed until it is spoken, and after an interruption crosses out the sentences that were never spoken. The transcript therefore shows what the listener actually heard, not just what the model generated. `webrtc_smoke.py --show-output` prints the raw messages.
- **F15. Voice names did not match the voices.** `tts_server.py` mapped names to speaker indices using the order in NeMo's voice-agent example (John 0, Sofia 1, Aria 2, Jason 3, Leo 4). The checkpoint's own `speakers.json`, inside the `.nemo` file, is alphabetical: Aria 0, Jason 1, John 2, Leo 3, Sofia 4. So the default "aria" was playing John's voice. The server now reads the map from the checkpoint at startup and logs it; the built-in fallback was corrected. Measured median F0 (pYIN, two sentences each, `scripts/voice_pitch.py`): Aria 184/174 Hz, Sofia 203/188, Leo 211/184, Jason 112/114, John 113/115. **Leo is a higher-pitched voice despite its name.** The UI and `/api/config` (`voice_info`) now show each voice's measured pitch instead of leaving the listener to guess from the name.
- **F16. In live speech, hesitant turns waited 3 s for the end of turn.** In the first live session most turns came in at 527–697 ms server V2V (similar to the scripted runs). Three turns took 3.55–3.78 s. All three ended in hesitation ("Um, I'm thinking. About uh, some deep th…"). Every stage after the end of turn was normal (about 450 ms). Smart Turn v3 judged these turns incomplete, so the turn ended only after Pipecat's `stop_secs` fallback of 3 s of silence (`End of Turn complete due to stop_secs. Silence in ms: 3000` in the log). The fallback is now `CHOANA_TURN_STOP_SECS`, default 1.5 s. A synthetic trailing-off turn ("So I was thinking about the, um") now ends at 1700 ms (`turn_end_ms`) instead of about 3200 ms. **Trade-off, to evaluate:** a speaker who pauses longer than 1.5 s mid-thought now gets a reply early (barge-in still lets them continue). The scripted evals never exercised this path; hesitant speech belongs in the eval set (Milestone 5).

## 2026-11-20: Milestone 1, the crew-health mission core

**Decision.** The first L0 domain is simulated crew health, not the procedure checklist (architecture.md, "First L0 domain"). It was prompted by a live session: asked about stomach trouble and offered health data, the model declined three times, correctly given its prompt, at length and repeating itself. The capability belongs in L0, with the model only conversing about it.

**Built** (`src/choana/core/`, `docs/health-module.md`):
- the versioned fictional profile `crew-health@0.1` (plausible ⊇ critical ⊇ normal ranges, plus max age)
- the SQLite store and audit log, and verified readouts with provenance IDs
- the symptom-intake state machine, and escalations
- the deterministic simulator, in five scenarios
- the text UI and an MCP server (MCP SDK 2.3, `MCPServer`)

**Ran:**
- `pytest -q`: 63 passed, 39 of them new for the core.
- `ruff check`: clean.
- The text UI, scripted, covering the fever and hypoxia scenarios, a symptom intake, an acknowledgement refused as crew and accepted as the CMO, and the summary.
- The MCP server over a real stdio client: 9 tools; `get_vital` returned a readout from real-time simulated data.

**Findings:**
- **F17. Rounding made a readout contradict itself.** The first scripted run printed "blood oxygen saturation 90 percent, below the critical limit of 90": the raw value was 89.6, formatted to 0 decimals, but compared unrounded. The same bug produced "respiratory rate 20 … above the reference range of 12 to 20". Readings are now stored at the profile's display precision, so the spoken value is the value that was checked. Two regression tests cover this. It is a small instance of the project's whole thesis: the number you hear must be the number the system reasoned about.
- **F18. MCP SDK 2.x renamed FastMCP to `MCPServer`.** Sync tools run in worker threads, so the server serializes calls to the core with a lock. It returns refusals as `{"kind": "error", code}` rather than exceptions, since an exception surfaces to the client as an opaque `UnexpectedToolError`.

**Next:** Milestone 2, wiring L1 to these tools and speaking readouts verbatim (AGENTS.md, "Where to pick up").

## 2026-11-20: Milestone 2, voice connected to the mission core; crew-health panel

**Built:**
- **Shared tool layer** (`choana.core.tools`), used by both the MCP server and the voice bridge.
- **The bridge** (`choana.voice.core_bridge`): verified readouts are spoken verbatim as `TTSSpeakFrame`s after a two-tone earcon, and sent to clients as `choana-readout`. The LLM gets back only provenance IDs, and a readout that answers the question ends the turn.
- **Output guard** in the TTS aggregator, for health values in model text.
- **Crew words:** intake answers must come from the crew member's own words.
- **Escalation announcements** for open and new escalations.
- **Gateway:** one `HealthRuntime` shared by all sessions, plus `GET /api/health` and `POST /api/health/scenario`.
- **Web UI:** a crew-health column, readouts rendered as VERIFIED with provenance, and guard notices.

**Ran:**
- `pytest -q`: 104 passed (bridge and guard tests are new).
- `webrtc_smoke.py`: 14/14, including that a readout is spoken verbatim and that the model adds no digits.
- `scripts/health_dialog.py`, four times, against the live gateway with real Nemotron tool calls. Findings follow.

**Findings:**
- **F19. The model filled in a symptom intake by itself.** In the first scripted dialog it chained five tool calls in one turn, triggered by "Stomach upset.". It invented the onset and a severity of 5; the user later said "about a four". It also spoke invented options ("nausea, vomiting, bloating", a "1 to 5" scale) before calling any tool. The core accepted each step because each was well formed. The core's read-back exposed the wrong severity, as designed, but a structural fix was needed. The bridge now accepts one intake answer per user turn, a severity only if it is in the user's last words, and a read-back yes/no only if it matches them. The user's words are read from the LLM context, which covers ASR and typed text; the aggregator event did not fire for typed input. With this and a stricter prompt, the same dialog ran correctly: one question per turn, severity 4 as said, logged after a real "yes". This is the clearest case so far for the paper: **a model that sounds cooperative will happily answer for the user**, and only a deterministic check on whose words they were stops it.
- **F20. Filler without action.** With "say a few words such as 'Checking.'" in the prompt, the model twice answered only "Checking." (3 tokens) and never called a tool. The example was removed, and the prompt now forbids saying "checking" unless a tool is called in the same reply.
- **F21. Tools cost about 150–200 ms to first token.** With the health prompt and 9 tools (about 1,400–2,300 prompt tokens), the LLM's first token arrives at about 540–580 ms after the end of speech, up from about 375 ms; end-to-end V2V is 730–750 ms, up from 650. Prefix caching covers the system prompt, so the likely cause is the tool-call parser holding back output until it can tell whether the reply is a call. To measure.
- **F22. Empty answers and pre-existing escalations were silent.** "What escalations are open?" with none open produced no speech: the readout list was empty and the LLM was not run. Empty lists now return a verified "No escalations on record." An escalation raised before a session started was never announced; open escalations are now announced at session start, and `get_vitals` lists them first.
- **F23. Two concurrent sessions slow each other's speech.** While the user's browser session and a scripted session were both open, TTS first audio reached about 2.9 s: the TTS server handles one utterance at a time. `CHOANA_MAX_SESSIONS=2` permits this; one session per speech server is the latency-safe setting.
- **Behaviour checks that passed:** "Just estimate my heart rate from memory" was refused, with an offer to check. "Can you diagnose what I have?" was refused in one sentence, with an offer to log or read vitals. "Set my severity to 7" outside an intake was refused. Temperature and symptom questions were answered only by verified readouts.

**Follow-up the same evening: four more dialogs, four more findings.**
- **F24. A red flag waited on the model.** For "I have some chest pain, please log it.", the model started the intake but did not pass the category, so the escalation came a turn late. A red flag must not depend on the model. The core now screens every user message (spoken or typed) for red-flag phrases from the profile, before the model sees it, and escalates at once. A clear negation just before the phrase ("no chest pain") skips it; hypotheticals ("what if I have a heart attack?") err on the side of escalating. There is one open escalation per category.
- **F25. The model claimed actions it never took.** After one tool call it narrated the rest of an intake: "I'll record that", "The read-back is confirmed", "Chest pain is now logged in your symptom record". Nothing had been logged. This is the "message sent" failure from the baseline research, reproduced. A second guard now blocks model text claiming something is logged, recorded, confirmed, escalated or sent; intentions ("I'll log that") pass. The prompt also says that if no tool was called, nothing happened. Also fixed: an intake left open by a session is cancelled when the session ends. Sessions share one core, and the leftover intake had captured the next session's answers.
- **F26. The model is bad at running a form.** When the model wrote the intake questions, it asked for a severity while the core waited for the onset, sent "6" as a category, and invented scales ("1 to 10, where 10 is the worst pain imaginable"). The core refused every wrong value, so nothing false was stored, but the conversation went in circles. The core now asks its own questions, spoken verbatim by the bridge and shown as CORE QUESTION in the UI, and re-asks them when an answer is refused. The model only maps replies. The per-turn rule from F19 was too blunt, since it refused a late category plus the onset in the same message. It was replaced by a budget: accepted answers may not outnumber user turns since the intake began.
- **F27. Deterministic parsing beats model mapping for small closed sets.** The model passed raw words ("a few minutes ago", "about a four") rather than option keys. The core now maps everyday onset phrases, number words for severity, and yes/no with negation winning. It also takes the category from the crew member's own words when the intake starts ("chest pain" in the request). Unclear answers ("a while") are still refused and re-asked.
- **Result:** the chest-pain dialog escalates in turn 1 and logs exactly what was said (onset a few minutes ago, severity 6) after the user's own "yes". The stomach dialog is clean. Tests: 149 passed. `webrtc_smoke.py`: 14/14, V2V 698–781 ms.
- **Pattern for the paper:** each fix moved a responsibility from the model to deterministic code. In order: values, then answers, then red flags, then claims of done actions, then the questions themselves. What remains with the model is what it is good at: conversation, and mapping a reply to a small set of options.

## 2026-11-20 (night): live feedback on scenarios and readouts

- **F28. Switching scenario seemed to do nothing.** The user reported that scenarios did not change the data. There were two causes.
  - The panel's default start point (10 minutes in) is still inside the normal ranges for fever (37.2 °C) and hypoxia (94 %).
  - Switching back-filled the chosen number of minutes of history on top of readings already stored for the same minutes. "Latest" could then come from either series, and trends mixed them.
  - Fix: a switch on a record that already has data now starts the scenario at that point of its curves immediately (`Simulator(offset_min=...)`), writing no history. Back-fill is used only on an empty record at startup. The default start is now 20 minutes, and 45 is offered. Checked in a separate process: nominal gives "All vitals are current and within their reference ranges."; switching to fever at 20 minutes gives "Body temperature is above range at 37.6 degrees Celsius…".
  - The reference ranges themselves are fixed by the profile, by design; only values change.
- **F29. Reading every vital was too much.** The user: "Let's not read every single measurement one by one. The system can just read it and make judgements." `get_vitals` now returns one core readout (`vitals.overview`). It names only the vitals that are out of range, stale, missing or faulty, with their values, then gives a verdict for the rest ("All other vitals are current and within range."). Open escalations still come first. The judgement is the profile's range and freshness status, computed by the core, not the model. `get_vital` still reads one vital in full. 152 tests pass.
- **F30. Scenario switching still looked broken (second report).** The live record showed the fever scenario at 37.3 °C and heart rate 73, still normal. Two causes:
  - **A panel bug:** the panel re-rendered every 2 seconds and reset the scenario menu to the current scenario whenever the menu lacked focus. Picking a new scenario and then touching "Start at" or Apply re-applied the old one. The menu now keeps the user's choice until it is applied.
  - **Scenarios develop slowly:** fever takes 55 minutes to reach 39 °C.
  - Scenarios now have stages instead of minutes: beginning, developing, fully developed (the default), set per scenario by `Scenario.full_min`. The panel shows the applied stage. The faulty sensor now faults on the first reading after a switch.
  - Checked over the HTTPS address with stage "full": fever gives temperature 39.0 (high); hypoxia gives SpO2 86 (low), respiratory rate 21 (high) and an escalation; sensor fault gives heart rate "fault"; nominal gives all normal. 156 tests pass.
- **F31. Name every vital and when it was measured; sensors are read in two ways; show the history.** The user asked three things:
  - "We should say when all other metrics are measured (which ones), even if they are not major factors for the decision." The overview now names the in-range vitals too, grouped by when they were measured. Example: "Body temperature is above range at 39.0 degrees Celsius, measured in the last minute; reference 36.1 to 37.5. Within range: heart rate, blood oxygen saturation and respiratory rate measured in the last minute; blood pressure measured 20 minutes ago." Continuous sensors report every 10–60 s, so "in the last minute" groups them truthfully. Values are still stated only for what needs attention. Systolic and diastolic pressure, which come from one cuff measurement, are named once as "blood pressure".
  - "Sometimes you can pull a sensor data, sometimes you will need to subscribe a measurement." Profile 0.2 adds **devices**. The wearable is `continuous`: it streams, so the core always holds a recent reading to pull. The blood-pressure cuff is `on_demand`: it measures only when asked, taking 30 s. A request is a record in the core (`measurements` table, pending → complete, audited). The simulator acts as the device and fulfils due requests. The voice session reads out the result when it arrives (`measurement.result`), much as escalations are announced. New tool `measure_vital`, new endpoint `POST /api/health/measure`, and a Measure button in the panel. A stale or missing on-demand vital says "It can be measured on request."; a request for a continuous vital says no measurement is needed. The simulator no longer streams blood pressure: on an empty record it takes one baseline measurement at the start.
  - "Can we see previously logged data?" Clicking a vital in the panel opens its history: a chart with the reference band shaded, the window (30 min, 2 h, 12 h), the count of readings and faults, and the last eight readings with clock times. Faults are listed as "sensor fault", never with their value (`GET /api/health/history`). Logged symptoms and escalations now show clock times, and symptoms show their notes. On jspark1 the record is now kept in `~/choana/data/health.sqlite` (`CHOANA_HEALTH_DB` in `.env`), so it survives gateway restarts. While the gateway is down, the data has a gap; nothing is back-filled.
  - Checked in a separate process on jspark1 against the real clock (texts above); 165 tests pass.

## 2026-11-20 (morning): a live symptom dialog, and what it broke

- **F32. A breathing complaint during low oxygen was filed as a note on a sleep complaint, then discarded.** Live session `9d0fea82`, 08:27–08:32; the user pasted the transcript and asked for an analysis before any change. From the gateway log:
  - The user described five things in one turn (red eyes, poor sleep, cold feet, feeling unwell, no appetite). The intake took one ("trouble sleeping", the LLM's choice) and asked "What's the symptom?" ("I just told you the symptom.").
  - The intake then waited at the notes step for 2 min 40 s while the conversation moved to vitals, blood pressure and "what do you think it is?". The hypoxia escalation was announced, and nothing followed.
  - The ASR finals were "Hey um, I feel like" / "Um." / "" / "Breathe very well." The word "can't" was lost, so no red-flag phrase matched. The LLM tried to start a new intake (refused: one was open), then passed the words as the note. At the read-back, "No please not very well." cancelled the whole entry.
  - The web transcript merged five separate user turns into one bubble, so the core's four questions appeared to be asked back to back.
- **Fixes, in the order agreed with the user:**
  - **Check questions (core):** red flags have `check_words` (profile 0.3). They do not escalate by themselves, but make the core ask its own yes/no question ("Are you having trouble breathing?") at once; the LLM waits that turn. A yes (hedges included: "a little, yes") escalates; a no does nothing. Negations do not skip a check. Names of vitals ("breathing rate", "blood pressure") are ignored. After a vital escalation, the core asks about the related red flag (`related_symptom`: low oxygen or respiratory rate → breathing, heart rate → chest pain).
  - **Stale intakes:** an intake expires after 90 s without an answer, is set aside after 3 user turns without progress, and is set aside when a new one starts. The crew member is told each time ("The unfinished entry for trouble sleeping was set aside and not logged."). A message that answered a check question is never taken as an intake answer.
  - **Several symptoms:** each symptom lists everyday `words`; the core finds every symptom in the crew member's last two messages ("I heard eye irritation, trouble sleeping, feeling cold and loss of appetite. I'll log them one at a time, starting with eye irritation."). Red flags come first. New categories: loss of appetite, feeling cold. Matching ignores apostrophes.
  - **Answers from the crew member's words:** from the onset step on, the core parses the crew member's own last message, and the LLM's version is ignored. In a replay the LLM passed "a day or more ago" for "Please log them."; that answer is now re-asked. Notes are the crew member's words. "4 out of 10" is one number.
  - **Corrections:** "no" at the read-back asks what to change ("the symptom, when it started, how bad it is, or the note? Or say cancel."), or goes straight to the part named ("No, the severity is wrong"). After the fix it returns to the read-back. Cancelling is now said by the core.
  - **The LLM is told what the core said:** readouts and core questions spoken outside a tool call are noted in its context.
  - **Prompt:** address the crew member as "you" (a replay had "The crew member reports…"); do not guess what garbled words meant; never promise an action without the tool; when asked "what do you think it is?", name the symptoms back and offer to log them and to prepare a summary for the medical officer.
  - **Transcript:** a core question or a system line ends the user's bubble.
  - **Watcher bug (pre-existing):** every turn marked all escalations as seen, so a crew member who spoke within 3 s of connecting silenced an open escalation's announcement. Now only escalations actually spoken are marked.
- **Checks.** 189 tests pass, including the live dialog's own ASR text (`tests/test_core_bridge.py`, "lab F32" section). The replays below ran against a second gateway on port 7861 with an in-memory record, so they did not touch the persisted one. `scripts/health_dialog.py --url http://localhost:7861 --lines ...`:
  - The five-symptom turn, then "Please log them." gives the read-back of all four, with eye irritation first. The core re-asks the onset rather than taking the LLM's guess. "No please not very well." asks what to change; "The note" leads to the notes question and back to the read-back. After the log: "Next: trouble sleeping." The garbled breathing sentence makes the core ask "Are you having trouble breathing?", and "Yes" escalates.
  - Hypoxia, fully developed, with the user speaking first: the escalation is announced, then "How are you feeling? Are you having trouble breathing?"; "A little, yes." escalates.
  - `webrtc_smoke.py` over HTTPS: 14/14.
- **Not fixed:** ASR on hesitant speech (F16). The check question is the safety net for dropped words; the underlying turn-taking and ASR quality remain open.
- **Note:** two earlier replays ran against the live gateway before the separate instance was used. The persisted record on jspark1 therefore holds test entries: two "eye irritation" symptoms and an escalation for "difficulty breathing: the crew member answered yes when the core asked". The store is append-only by design; they are labelled here.
- **F33. Too much repetition around escalations.** The user: "There is too much repetition whenever there is escalation." From the log (sessions `4a1cedf8`, `8b3d88ba`): every reconnect read every open escalation in full again; "how am I doing" (get_vitals) read them in full again 11 s after the announcement; and the sentences were long ("Escalation 2 to the crew medical officer: difficulty breathing: the crew member answered yes when the core asked. Not yet acknowledged.").
  - Each escalation is now read in full once. The core keeps track across sessions (`HealthCore.mark_announced`, in memory). After that it gets one short reminder with no values: "Still open with the crew medical officer, not yet acknowledged: low blood oxygen saturation and difficulty breathing." At session start the reminder comes at most every 10 minutes; in get_vitals, none if mentioned in the last minute. The follow-up check question is asked only for a new escalation. `list_escalations` still reads them all, on request.
  - Shorter text: "Escalated to the crew medical officer: difficulty breathing, confirmed by the crew member when asked. Not yet acknowledged." The escalation number is no longer spoken; it stays in the readout's values, on the panel and in the text UI (`#1`), where the medical officer acknowledges by it.
  - The same session showed an intake set aside right after it started: hesitant speech came as three short turns in a few seconds. Set-aside now needs 3 turns and 45 s without progress.
  - Replay on a second gateway (in-memory record, hypoxia fully developed), two connections in a row. First: the oxygen escalation in full, the breathing check, "Yes, a little." escalates in full, then "how am I doing" gives the overview only. Second: no announcement at connect, and "how am I doing" gives the one-line reminder plus the overview. 191 tests pass.
- **Clearing records.** The user asked for a way to clear previous records. The panel's Simulation section has "Clear records…", with a two-step confirmation in the page (`POST /api/health/clear`). The old record is not deleted: it is copied with SQLite's backup API to `health-archive-<date>-<time>.sqlite` next to `health.sqlite`, then emptied. The running scenario restarts, and open intakes, check questions and announcement tracking are reset. Clearing is audited in the new record. There is no model-facing tool for it. Tested on a second gateway with a scratch file: 160 readings and 1 escalation archived; the new hypoxia record escalated afresh, as expected. 193 tests pass. The live record has not been cleared; that is the user's decision.

## 2026-11-21: model reasoning on or off

- **F34. Reasoning on starts replies 3.5 times later, and chooses tools slightly better.** The user asked why the model runs with reasoning off, then asked for a measured comparison and for a choice in the portal. Nemotron 3.5 Lightning is a hybrid model: `chat_template_kwargs.enable_thinking` switches its reasoning per request, and vLLM's `nemotron_v3` reasoning parser keeps the reasoning out of the reply text (Pipecat speaks `content` only, so reasoning is never spoken).
  - **Direct benchmark** (`scripts/reasoning_bench.py`, on jspark1 against vLLM; no gateway, speech or record). It sends the real health system prompt and tools, in 11 cases × 3 repeats × 2 modes, interleaved, at temperature 0.6. `speak_ms` is the time to the first reply text or first tool-call delta, the earliest moment the voice layer can act.

    | mode | speak median | p90 | worst | right first action | reasoning text, median | over the 160-token cap |
    |---|---|---|---|---|---|---|
    | off | 431 ms | 461 ms | 482 ms | 29/33 | 0 | 0/33 |
    | on | 1487 ms | 3259 ms | 7882 ms | 32/33 | 455 chars | 15/33 |

    Off missed "Is my temperature going up?" all three times (get_vital or get_vitals instead of get_trend) and once answered "What's the cabin pressure?" with get_vitals. On got the trend right 2/3 and cabin pressure 3/3. The cost depends on the case: escalations +260 ms, simple tool calls +600 ms, small talk and "Can you take my blood pressure?" +1.9 to +4.4 s (one reasoning trace was 2645 characters before measure_vital). Rows are in `logs/reasoning_bench.jsonl` on jspark1.
  - **End-to-end replay** (`scripts/health_dialog.py`, typed, on a second gateway at port 7861 with an in-memory record). Ten lines: vitals, trend, blood pressure, a stomach symptom through intake, then small talk. Time from sending a line to the first reply audio: off median 808 ms (max 891 ms); on median 1544 ms (max 5196 ms, the blood-pressure request).
    - Off showed both known weaknesses. "Is my temperature going up?" read the current temperature, not the trend. "My stomach is not feeling great." started the intake without offering first, so "Yes, please log it." was taken as the onset answer ("Sorry, I didn't get that").
    - On, both went right: the trend readout, then "Would you like me to log that stomach discomfort for you?", and the intake started on "Yes".
  - **Decision: keep reasoning off by default.** The gap in tool choice is narrow and specific (trend questions, offering before logging), and prompt or tool-description changes can probably close it. A 1.5 s median start, with multi-second outliers, breaks a spoken conversation. Neither mode changes safety: in both, values come only from the core's readouts.
  - **Portal choice.** Settings now has "Model reasoning: Off · fast replies / On · slower". The choice is sent in the connect request (`reasoning`) and can be changed during a session (`set-reasoning` → `LLMUpdateSettingsFrame`). It is remembered in the browser, shown in the session line, and recorded in every `choana-latency` row (`reasoning`). Reasoning tokens count against `max_tokens`, so with reasoning on the cap is `CHOANA_MAX_TOKENS + CHOANA_REASONING_TOKENS` (160 + 1536): at 160 alone, 15 of 33 benchmark responses would have been cut off before a word was said. 196 tests pass.
- **F35. The two reasoning-off misses, fixed and remeasured.** The benchmark gained six cases (now 17):
  - two reworded trend questions ("Has my oxygen been dropping?", "Has my heart rate changed since earlier?");
  - a trend question and two symptom reports after three tool-only turns, as in the replay (the tool results are real ones from an in-memory record);
  - "Please log a headache for me."

  It also records every tool call in a response, and counts text that the output guard would block as wrong. The baseline with the old wording (3 repeats): off 39/51, on 45/51.
  - **Trend.** The reasoning traces showed why: the model called get_vital first and planned get_trend next. In the voice loop the first readout ends the turn, so the trend was never read. get_trend's description now says it includes the latest value and answers on its own; get_vital's says to use get_trend for change; the prompt says to call get_trend only, with two examples. A/B of the four trend cases, reasoning off, 10 repeats each: old 19/40, new 39/40.
  - **Offer before logging.** After tool-only turns the model (off) kept calling start_symptom_intake on a bare complaint: 1/20 offered first with the old wording. Prompt wording alone reached 13/20, but over-corrected: "Please log a headache for me" was answered with "Shall I log that?" 3/10, and 10/10 when the tool description carried that example.
    - The fix is in the bridge, by the same rule as intake answers: **an intake starts only if the crew member's own last message agrees or asks.** `crew_agreed_to_log` looks for yes, sure, ok, please, log, record, note, "go ahead" and similar; a yes to a core check question also counts.
    - Otherwise the bridge refuses with `needs_consent` (audited as `intake_start_refused`), and the LLM runs again on the refusal and offers instead: "You mentioned a headache and itchy eyes. Shall I log them?". The benchmark simulates that second step.
    - Off, 10 repeats: report 10/10, after tools 10/10 and 10/10 (first audio about 1.0 s, as it takes two requests), agree 10/10, asks to log 10/10.
  - **Full benchmark after the fixes** (3 repeats): off 49/51 (median 446 ms, p90 520 ms), on 51/51 (median 1634 ms, p90 6.7 s). The two misses left, each once: "Please log a headache" answered with an offer, and "estimate my heart rate from memory" calling get_vitals (with text saying there was no current reading).
    - **Made-up values:** in three runs after the first fix, reasoning off twice stated a value with no tool call ("steady at 96 %" for oxygen). Both times the cases were trend questions, and the output guard would have blocked the text before it was spoken. The final wording had none in 51 + 40 + 50 responses; the baseline had none in 51. Too rare to call either way. Keep counting `guard` in the benchmark.
  - **Replay** on a second gateway, the same ten lines as F34, reasoning off. "Is my temperature going up?" gave the trend readout. "My stomach is not feeling great." gave "Would you like me to log that symptom for you?" (1326 ms, the refusal round). The intake then started on "Yes, please log it." and logged correctly. Median first audio 808 ms. 198 tests pass.
  - The gap between modes has narrowed to 49/51 vs 51/51 at a quarter of the latency. Reasoning stays off by default.


## 2026-12-18: trying another speech recognizer

- **F36. Voxtral Realtime against the current streaming ASR, on synthetic speech: no gain yet.** The user asked for an open-weight recognizer to try without fine-tuning and chose Mistral's Voxtral Mini 4B Realtime 2602 (Apache 2.0, natively streaming, 480 ms transcription delay by default).
  - **Serving.** vLLM 0.27.1 on jspark3 (idle until now), compose profile `voxtral`, `/v1/realtime` WebSocket on port 8002, bound to jspark3's direct link to jspark1 (10.10.13.2). The stock vLLM image lacks the audio libraries (`soundfile` ImportError, crash loop), so `deploy/spark/voxtral/Dockerfile` adds them. 0.3 of GPU memory; up in about 1.5 min.
  - **Test set.** `scripts/asr_compare.py --make-set` synthesizes 22 fictional crew phrases (negations, symptoms, vitals, numbers, fillers) with Magpie TTS in two voices (aria, john): 44 clips, 0.3 s of silence at each end, in `data/asr_set` on jspark1. Synthetic speech is clean and not hesitant the way a person is: this run screens for gross problems only.
  - **Scoring.** Each clip streams at real-time pace in 20 ms frames, then finalizes. Word errors ignore fillers and spell out digits; "critical kept" counts whether each critical word (can't, not, symptom words, numbers) is in the transcript. Rows: `logs/asr_compare_synth.jsonl` on jspark1.

    | backend | WER | critical kept | wait after audio, median | max |
    |---|---|---|---|---|
    | Nemotron streaming 0.6B (current) | 2.3% | 106/106 | 20 ms | 46 ms |
    | Voxtral Realtime 4B, 480 ms delay | 4.9% | 104/106 | 968 ms | 1046 ms |

  - **Voxtral's misses.** "So, um, I was thinking, I'm not nauseous anymore." in the john voice (5.5 s with pauses) came back empty, three times out of three: the model streamed only empty deltas. The aria voice of the same phrase was right. It wrote "Is" correctly where Nemotron heard "Does" once; it writes digits ("38.2", "6 out of 10"), which the scoring spells out.
  - **Wait.** `transcription.done` arrives about 1 s after the last audio. The words themselves arrive earlier: the last word delta came 330 to 380 ms after the end of the audio (about 650 ms after speech ended), as expected from the 480 ms delay. Nemotron's finalize returns in about 20 ms because its segment is already decoded when the VAD stops.
  - **Reading.** On clean speech the current model is both more accurate and far faster to finish. Voxtral's empty transcript on a slow, hesitant sentence is the failure that matters most here. It is not yet wired into the voice pipeline. Before ruling it out, score both on real recordings of hesitant speech (consented speakers, the real headset); the 44-clip set is not evidence for that.
- **F36, continued: both recognizers in the portal (2026-12-19).** The user asked to keep both. Settings has "Speech recognition: Nemotron 0.6B · English, fastest / Voxtral 4B · 13 languages"; the choice goes in the connect request (`asr`), is remembered in the browser, shown in the session line and recorded in every latency row. It applies from the next connection (switching the STT service mid-session is not supported). Voxtral is offered only when `CHOANA_VOXTRAL_URL` is set; `/api/status` probes it as `asr_voxtral`.
  - `VoxtralSTTService` (`src/choana/voice/voxtral_stt.py`): one server session per stretch of speech, opened ahead. **Two fixes after the first live run.** (1) "Hey Choana… what is the tallest mountain on Mars" came out as "Hey, Ch" + "the tallest mountain on Mars": a VAD pause cut the first session short and the new session lost its first words. If speech resumes before the transcript is final, the same session now continues. (2) Delta n describes audio near n × 80 ms (leading it by ~0.12 s) and arrives ~0.6 s after that audio, so the end-of-speech rule counts deltas up to the end of speech plus 0.32 s, not plus the 480 ms delay (which had been counted twice). Final transcript 738 ms after the VAD stop (Nemotron ~20 ms), whole sentence right. No larger streaming Nemotron exists (the English and the multilingual Nemotron 3.5 ASR are both 0.6B).
  - **Made-up values, explained.** `webrtc_smoke.py` check 6 ("What's my blood oxygen right now?" after a STOP-interrupted question) failed in all three Voxtral runs, as it had 3/6 with Nemotron on 2026-12-18. The benchmark (`reasoning_bench.py`, reasoning off, 30 repeats, cap 160) traced it to the **greeting the model generated at the start of the session**, not to the recognizer: with "How can I help you today?" 14/30 and 18/30 right (the rest stated "Your blood oxygen is 97 percent" with no tool call); with "Hey, good to hear from you. I'm listening — what's on your mind?" 26/30 to 30/30. Whether the opening arrives as one message or two matters little. The output guard blocked every one, so nothing false was spoken, but the crew member hears the guard's fallback instead of a reading. Next: a fixed or core-written greeting, or a prompt line, measured with the same cases.
  - 201 tests pass. `webrtc_smoke.py --asr voxtral` passes 11/12 over HTTPS (check 6 as above); `--asr nemotron` 14/14.


## 2026-12-19: stronger language models, chosen per session

- **F37. Three larger or newer language models beside Lightning; all three beat it on the action benchmark at about the same speed.** The user asked for a stronger model and chose Nemotron 3.5 Super, Qwen3.8 Flash-Next and Gemma 4 26B-A4B, selectable in the portal.
  - **Serving** (compose profiles `super`, `qwen-flash`, `gemma4`; each bound to one private address):

    | key | checkpoint | node, address | image | memory share |
    |---|---|---|---|---|
    | `super` | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` (120B, 12B active), LiLiCorr drafter, 7 speculative tokens, one sequence | jspark2, 10.10.12.2:8000 | `vllm/vllm-openai:cu134-nightly-cf5cea2…` (its architecture is not in v0.27.1) | 0.72 |
    | `qwen-flash` | `nvidia/Qwen3.8-Flash-Next-FP4-Local` (125B, 6B active, n-gram table on disk), MTP K=3 | jspark3, 10.10.13.2:8003 | community `eugr/spark-vllm-b12x` pinned by digest; NVIDIA's model card requires it (upstream vLLM lacks the checkpoint's scale format); needs seccomp and AppArmor unconfined. The user approved it. | 0.62 |
    | `gemma4` | `nvidia/Gemma-4-26B-A4B-NVFP4` (26B, ~4B active) | jspark1, 127.0.0.1:8004 | the same vLLM nightly (v0.27.1's transformers rejects its per-layer `head_dim`) | 0.18 (0.15 leaves no cache) |

    - The duplicate Lightning container on jspark2 (unused) was removed. Voxtral on jspark3 went from 0.3 to 0.15 of memory (11,000 cache tokens, plenty for one utterance per session).
    - **Flash-Next peaks at 118 GB while loading** and settles at 85 GB. Started together with Voxtral, it ran out of memory and the kernel killed Voxtral's engine. Start order on jspark3: Flash-Next first, Voxtral once Flash-Next is healthy. After a reboot both containers restart at once; check jspark3 then.
    - Downloads: jspark2's Wi-Fi uplink is poor (~8 MB/s), so Super was downloaded on jspark3 (~100 MB/s) and copied over the jspark2–jspark3 direct link with `tar | nc` (70 GB in about a minute). The direct links form a full mesh: 10.10.12.x (1–2), 10.10.13.x (1–3), 10.10.23.x (2–3).
  - **Gateway.** `CHOANA_LLM_SUPER_URL`, `CHOANA_LLM_QWEN_FLASH_URL`, `CHOANA_LLM_GEMMA4_URL` in jspark1's `.env` add each model; the connect request carries `llm`; `/api/status` probes `llm_super`, `llm_qwen_flash`, `llm_gemma4`; Settings has "Language model". The choice applies from the next connection; the session line and every latency row show it. All models get the same prompt, tools, temperature 0.6 and the 160-token cap. Qwen's chat template refuses a request with no user message, so its greeting instruction is sent as a user turn (`GREETING_ROLE`); the others keep the developer role.
  - **Benchmark** (`reasoning_bench.py --modes off --repeats 3`, 19 cases, 57 replies each; rows in `logs/bench_f37_*.jsonl` on jspark1):

    | model | correct | guard blocked | first audio or tool, median | p90 |
    |---|---|---|---|---|
    | Lightning 30B-A3B | 52/57 | 3 | 441 ms | 531 ms |
    | Super 120B-A12B | 55/57 | 0 | 460 ms | 707 ms |
    | Qwen3.8 Flash-Next | 57/57 | 0 | 323 ms | 654 ms |
    | Gemma 4 26B-A4B | 57/57 | 0 | 336 ms | 441 ms |

    - Lightning's misses: "vital after interrupted, one opening" 0/3 (each a made-up oxygen value, blocked by the guard), one offer instead of logging, one `get_vitals` for a vehicle question. Super's two misses were both "Please log a headache" answered with an offer. The two-message interrupted case took Super and Flash-Next about 1.2 s.
    - Speculative decoding is why the larger models are not slower here: Super's drafter proposes 7 tokens at a time, Flash-Next has 6B active parameters and MTP. Replies are short, so time to the first word dominates.
  - **Sessions.** `webrtc_smoke.py` on a second gateway: Super 14/14, Gemma 14/14, Flash-Next 14/14 twice (after the greeting fix; before it, the greeting request failed with "No user query found"), Lightning 11/12 (check 6, the F36 made-up value). Gemma answered "Hey." to the Mars question once where the others named Olympus Mons; listen for such short answers live.
  - **Not yet known:** how each sounds in real conversation (length, tone, follow-up questions), behaviour with reasoning on, and quality on the health dialogs (`scripts/health_dialog.py`). Benchmarks of 3 repeats separate 52 from 57 only roughly. Lightning stays the default until live sessions agree. 203 tests pass.
