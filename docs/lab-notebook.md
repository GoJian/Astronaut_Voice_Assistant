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
