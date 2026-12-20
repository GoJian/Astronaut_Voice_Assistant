"""Choana conversation layer (L1): streaming ASR -> local LLM -> streaming TTS.

`run_pipeline()` runs one voice session on any Pipecat transport. It is used by:
  * the Choana gateway (choana.server), which serves the web UI and WebRTC
    signaling: `python -m choana.server`
  * the Pipecat dev runner, for the eval harness: `python -m choana.voice.bot -t eval`

Client protocol (RTVI over the WebRTC data channel; see docs/interface.md):
  client -> bot  send-text                  typed input, answered like speech
  client -> bot  client-message "stop"      interrupt the bot now (no LLM involved)
  client -> bot  client-message "set-voice" {"voice": str}
  client -> bot  client-message "set-reasoning" {"reasoning": bool}   model reasoning on/off
  The speech recognizer is chosen at connect (requestData "asr": nemotron | voxtral), and so is
  the language model (requestData "llm": lightning | super | qwen-flash | gemma4, if configured).
  bot -> client  server-message {"type": "choana-session", ...} once on client-ready
  bot -> client  server-message {"type": "choana-latency", ...} after each turn
  bot -> client  server-message {"type": "choana-readout", ...} each verified readout (Milestone 2)
  bot -> client  server-message {"type": "choana-guard", ...} when model text was blocked
Configuration: see choana.config.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass

from loguru import logger
from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.evals.transport import EvalTransportParams
from pipecat.frames.frames import LLMRunFrame, LLMUpdateSettingsFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frameworks.rtvi.frames import RTVIServerMessageFrame
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.turns.user_stop.turn_analyzer_user_turn_stop_strategy import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies, default_user_turn_start_strategies
from pipecat.utils.text.markdown_text_filter import MarkdownTextFilter
from pipecat.workers.runner import WorkerRunner

from choana.config import VOICES, Config
from choana.core.runtime import HealthRuntime
from choana.voice.core_bridge import CoreBridge, make_user_words_tap
from choana.voice.latency import TurnLatencyObserver
from choana.voice.magpie_tts import MagpieTTSService
from choana.voice.nemotron_stt import NemotronSTTService
from choana.voice.voxtral_stt import VoxtralSTTService
from choana.voice.prompts import CONVERSATION_SYSTEM_PROMPT, GREETING_INSTRUCTION, HEALTH_SYSTEM_PROMPT
from choana.voice.text_aggregation import GUARD_REPLACEMENT, STATUS_REPLACEMENT, health_value_claim, status_claim

transport_params = {
    "webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True),
    # Pipecat eval harness (evals/*.yaml); see docs/lab-notebook.md.
    "eval": lambda: EvalTransportParams(audio_in_enabled=True, audio_out_enabled=True),
}


@dataclass
class SessionOptions:
    """Per-session choices a client may send in its connect request."""

    voice: str | None = None
    greet: bool = True
    reasoning: bool = False  # model reasoning before replying: slower, see lab F34
    asr: str = "nemotron"  # speech recognizer: nemotron | voxtral (if configured), lab F36
    llm: str = "lightning"  # language model, see LLM_BACKENDS (if configured), lab F37

    @classmethod
    def from_request(cls, data: dict | None) -> SessionOptions:
        data = data or {}
        voice = data.get("voice")
        return cls(
            voice=voice if voice in VOICES else None,
            greet=bool(data.get("greet", True)),
            reasoning=data.get("reasoning") is True,
            asr=data.get("asr") if data.get("asr") in ASR_BACKENDS else "nemotron",
            llm=data.get("llm") if data.get("llm") in LLM_BACKENDS else "lightning",
        )


ASR_BACKENDS = {
    "nemotron": "Nemotron streaming 0.6B, English",
    "voxtral": "Voxtral Realtime 4B, 13 languages",
}


LLM_BACKENDS = {
    "lightning": "Nemotron 3.5 Lightning 30B-A3B",
    "super": "Nemotron 3.5 Super 120B-A12B",
    "qwen-flash": "Qwen3.8 Flash-Next 125B-A6B",
    "gemma4": "Gemma 4 26B-A4B",
}


# Qwen's chat template refuses a request without a user message ("No user query found"), so its
# greeting instruction goes in as a user turn; the other models keep the developer role.
GREETING_ROLE = {"qwen-flash": "user"}


def llm_endpoint(cfg: Config, llm: str) -> tuple[str, str, str]:
    """(base URL, served model name, key) of the session's language model; the default if the
    chosen one is not configured."""
    endpoints = cfg.llm_endpoints()
    key = llm if llm in endpoints else "lightning"
    url, model = endpoints[key]
    return url, model, key


def make_stt(cfg: Config, asr: str):
    """The session's speech recognizer. Voxtral only if CHOANA_VOXTRAL_URL is set."""
    if asr == "voxtral" and cfg.voxtral_url:
        return VoxtralSTTService(url=cfg.voxtral_url), "voxtral"
    return NemotronSTTService(url=cfg.asr_url), "nemotron"


def reasoning_settings(cfg: Config, on: bool) -> dict:
    """LLM settings for reasoning on or off. Reasoning tokens count against max_tokens, so with
    reasoning on the cap grows by CHOANA_REASONING_TOKENS (at 160 alone, 15 of 33 benchmark
    replies would have been cut off before a word was said; lab F34)."""
    return {
        "max_tokens": cfg.max_tokens + (cfg.reasoning_tokens if on else 0),
        "extra": {"extra_body": {"chat_template_kwargs": {"enable_thinking": on}}},
    }


def make_tts(cfg: Config, voice: str):
    if cfg.tts_engine == "kokoro":
        from pipecat.services.kokoro.tts import KokoroTTSService

        return KokoroTTSService(settings=KokoroTTSService.Settings(voice="af_heart"))
    return MagpieTTSService(
        url=cfg.tts_url,
        voice=voice,
        use_cfg=cfg.tts_cfg,
        # The LLM sometimes answers in markdown despite the prompt; never read symbols aloud.
        text_filters=[MarkdownTextFilter()],
    )


async def run_pipeline(
    transport: BaseTransport,
    *,
    options: SessionOptions | None = None,
    session_id: str | None = None,
    handle_sigint: bool = False,
    idle_timeout_secs: float | None = None,
    cfg: Config | None = None,
    health: HealthRuntime | None = None,
) -> None:
    """Run one voice session. With `health` (or CHOANA_HEALTH=1 and none given), the LLM gets
    the crew-health tools and verified readouts are spoken verbatim (core_bridge.py)."""
    cfg = cfg or Config()
    if health is None and cfg.health:
        health = HealthRuntime(cfg.health_scenario, db=cfg.health_db)
        health.start()
    options = options or SessionOptions()
    session_id = session_id or uuid.uuid4().hex[:8]
    voice = options.voice or cfg.voice
    reasoning = options.reasoning

    stt, asr = make_stt(cfg, options.asr)
    llm_url, llm_model, llm_key = llm_endpoint(cfg, options.llm)
    llm = OpenAILLMService(
        base_url=llm_url,
        api_key="not-needed",
        settings=OpenAILLMService.Settings(
            model=llm_model,
            system_instruction=HEALTH_SYSTEM_PROMPT if health else CONVERSATION_SYSTEM_PROMPT,
            temperature=0.6,
            # Spoken replies are short; a cap bounds the worst case (a ~35 s list in eval run 2).
            # Reasoning is off by default: the conversation layer must start speaking fast
            # (lab F34: first reply text or tool call ~430 ms off, ~1.5 s median on).
            **reasoning_settings(cfg, reasoning),
        ),
    )
    tts = make_tts(cfg, voice)

    worker: PipelineWorker | None = None

    async def send_to_client(data: dict) -> None:
        if worker is not None:
            await worker.queue_frames([RTVIServerMessageFrame(data=data)])

    bridge: CoreBridge | None = None
    if health:

        async def speak_verified(text: str) -> None:
            if isinstance(tts, MagpieTTSService):
                tts.mark_verified(text)
            # Through the pipeline from the top: queued behind anything the LLM is saying, spoken
            # verbatim, never seen by the output guard (TTSSpeakFrame skips the text aggregator).
            await worker.queue_frames([TTSSpeakFrame(text=text, append_to_context=False, text_type="verified")])

        async def speak_core_question(text: str) -> None:
            await worker.queue_frames([TTSSpeakFrame(text=text, append_to_context=True, text_type="core")])

        bridge = CoreBridge(health.tools(), speak_verified, send_to_client, session_id, speak_plain=speak_core_question)
        bridge.register(llm)

        if isinstance(tts, MagpieTTSService):
            def guard(text: str) -> str | None:
                if (claim := health_value_claim(text)) is not None:
                    kind, replacement = "health_value", GUARD_REPLACEMENT
                elif (claim := status_claim(text)) is not None:
                    kind, replacement = "status_claim", STATUS_REPLACEMENT
                else:
                    return None
                logger.warning(f"[{session_id}] output guard ({kind}) blocked model text {text!r} (matched {claim!r})")
                asyncio.get_running_loop().create_task(
                    send_to_client(
                        {"type": "choana-guard", "kind": kind, "blocked": text, "matched": claim, "replacement": replacement}
                    )
                )
                return replacement

            tts.set_output_guard(guard)

    context = LLMContext(tools=bridge.function_schemas()) if bridge else LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(),
            # Smart Turn v3 ends a turn ~200 ms after speech when it judges it complete.
            # When it judges it incomplete (hesitations, trailing "um"), the turn ends only
            # after stop_secs of silence. Pipecat's 3 s made hesitant turns take 3.2-3.3 s
            # in the first live session (lab notebook F16).
            user_turn_strategies=UserTurnStrategies(
                start=default_user_turn_start_strategies(),
                stop=[
                    TurnAnalyzerUserTurnStopStrategy(
                        turn_analyzer=LocalSmartTurnAnalyzerV3(params=SmartTurnParams(stop_secs=cfg.turn_stop_secs))
                    )
                ],
            ),
        ),
    )
    processors = [transport.input(), stt, user_aggregator, llm, tts, transport.output(), assistant_aggregator]
    if bridge:
        mark = tts.mark_verified if isinstance(tts, MagpieTTSService) else None
        processors.insert(3, make_user_words_tap(bridge, mark))  # between user aggregator and LLM
    pipeline = Pipeline(processors)


    async def on_turn(row: dict) -> None:
        await send_to_client({"type": "choana-latency", **row})

    latency = TurnLatencyObserver(f"{cfg.log_dir}/latency.jsonl", cfg.run_label or session_id, on_turn=on_turn)
    latency.extra["reasoning"] = reasoning
    latency.extra["asr"] = asr
    latency.extra["llm"] = llm_key
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
        idle_timeout_secs=idle_timeout_secs,
        observers=[latency],
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )
    runner = WorkerRunner(handle_sigint=handle_sigint)
    await runner.add_workers(worker)
    rtvi = worker.rtvi

    @rtvi.event_handler("on_client_ready")
    async def on_client_ready(_rtvi):
        await send_to_client(
            {
                "type": "choana-session",
                "session_id": session_id,
                "voice": voice,
                "voices": VOICES,
                "llm_model": llm_model,
                "llm": llm_key,
                "llm_label": LLM_BACKENDS[llm_key],
                "reasoning": reasoning,
                "asr": asr,
                "asr_label": ASR_BACKENDS[asr],
                "health": bool(health),
            }
        )

    @rtvi.event_handler("on_client_message")
    async def on_client_message(_rtvi, msg):
        nonlocal reasoning
        if msg.type == "stop":
            logger.info(f"[{session_id}] STOP from client")
            await rtvi.broadcast_interruption()
        elif msg.type == "set-voice":
            new = (msg.data or {}).get("voice")
            if new in VOICES and isinstance(tts, MagpieTTSService):
                tts.set_voice_name(new)
                await send_to_client({"type": "choana-voice", "voice": new})
        elif msg.type == "set-reasoning":
            reasoning = (msg.data or {}).get("reasoning") is True
            await worker.queue_frames(
                [LLMUpdateSettingsFrame(delta=OpenAILLMService.Settings(**reasoning_settings(cfg, reasoning)), service=llm)]
            )
            latency.extra["reasoning"] = reasoning
            logger.info(f"[{session_id}] reasoning {'on' if reasoning else 'off'}")
            await send_to_client({"type": "choana-reasoning", "reasoning": reasoning})
        else:
            logger.warning(f"[{session_id}] unknown client message {msg.type!r}")

    @transport.event_handler("on_client_connected")
    async def on_client_connected(_transport, _client):
        logger.info(f"[{session_id}] client connected (voice {voice}, reasoning {'on' if reasoning else 'off'}, ASR {asr}, LLM {llm_key})")
        if options.greet:
            context.add_message({"role": GREETING_ROLE.get(llm_key, "developer"), "content": GREETING_INSTRUCTION})
            await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(_transport, _client):
        logger.info(f"[{session_id}] client disconnected")
        await runner.cancel()

    watcher = asyncio.create_task(bridge.watch_escalations()) if bridge else None
    try:
        await runner.run()
    finally:
        if watcher:
            watcher.cancel()
        if bridge:
            bridge.close()


# --- Pipecat dev runner entry point (used by the eval harness) ----------------------
async def bot(runner_args: RunnerArguments):
    transport = await create_transport(runner_args, transport_params)
    await run_pipeline(
        transport,
        options=SessionOptions.from_request(getattr(runner_args, "body", None)),
        handle_sigint=runner_args.handle_sigint,
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
    )


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
