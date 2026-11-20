"""Choana Milestone 0 voice loop: streaming ASR -> local LLM -> TTS, over WebRTC.

Run on the Spark that hosts the model services (deploy/spark/compose.yaml):

    .venv/bin/python -m choana.voice.bot -t webrtc

Then, from the Mac:  ssh -L 7860:localhost:7860 jspark1.echo-tint.ts.net
and open http://localhost:7860/client (a browser only grants microphone access
to localhost or HTTPS pages).

Configuration (environment variables):
  CHOANA_LLM_URL     default http://localhost:8000/v1
  CHOANA_LLM_MODEL   default lightning
  CHOANA_ASR_URL     default ws://localhost:8080
  CHOANA_TTS_URL     default http://localhost:8001
  CHOANA_TTS         magpie (default) | kokoro (CPU fallback; needs pipecat-ai[kokoro])
  CHOANA_VOICE       Magpie voice: aria (default), sofia, john, jason, leo
  CHOANA_TTS_FIRST_MAX  max characters in the first TTS chunk (default 32; sets time to first audio)
  CHOANA_TTS_CFG     1 (default) | 0: Magpie classifier-free guidance (0 is ~15% faster)
  CHOANA_RUN_LABEL   free-text label written with each latency record
  CHOANA_LOG_DIR     default ./logs
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.evals.transport import EvalTransportParams
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.utils.text.markdown_text_filter import MarkdownTextFilter
from pipecat.workers.runner import WorkerRunner

from choana.voice.latency import TurnLatencyObserver
from choana.voice.magpie_tts import MagpieTTSService
from choana.voice.nemotron_stt import NemotronSTTService
from choana.voice.prompts import CONVERSATION_SYSTEM_PROMPT, GREETING_INSTRUCTION

load_dotenv(override=False)

transport_params = {
    "webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True),
    # Pipecat eval harness (evals/*.yaml); see docs/lab-notebook.md.
    "eval": lambda: EvalTransportParams(audio_in_enabled=True, audio_out_enabled=True),
}


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def make_tts():
    if _env("CHOANA_TTS", "magpie") == "kokoro":
        from pipecat.services.kokoro.tts import KokoroTTSService

        return KokoroTTSService(settings=KokoroTTSService.Settings(voice="af_heart"))
    return MagpieTTSService(
        url=_env("CHOANA_TTS_URL", "http://localhost:8001"),
        voice=_env("CHOANA_VOICE", "aria"),
        use_cfg=_env("CHOANA_TTS_CFG", "1") == "1",
        first_max_chars=int(_env("CHOANA_TTS_FIRST_MAX", "32")),
        # The LLM sometimes answers in markdown despite the prompt; never read symbols aloud.
        text_filters=[MarkdownTextFilter()],
    )


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    stt = NemotronSTTService(url=_env("CHOANA_ASR_URL", "ws://localhost:8080"))
    llm = OpenAILLMService(
        base_url=_env("CHOANA_LLM_URL", "http://localhost:8000/v1"),
        api_key="not-needed",
        settings=OpenAILLMService.Settings(
            model=_env("CHOANA_LLM_MODEL", "lightning"),
            system_instruction=CONVERSATION_SYSTEM_PROMPT,
            temperature=0.6,
            # Spoken replies are short; a cap bounds the worst case (a ~35 s list in eval run 2).
            max_tokens=int(_env("CHOANA_MAX_TOKENS", "160")),
            # Reasoning off: the conversation layer must start speaking fast.
            extra={"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
        ),
    )
    tts = make_tts()

    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_aggregator,
            llm,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )

    log_dir = _env("CHOANA_LOG_DIR", "logs")
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        observers=[TurnLatencyObserver(f"{log_dir}/latency.jsonl", _env("CHOANA_RUN_LABEL", ""))],
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )
    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(_transport, _client):
        logger.info("Client connected")
        context.add_message({"role": "developer", "content": GREETING_INSTRUCTION})
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(_transport, _client):
        logger.info("Client disconnected")
        await runner.cancel()

    await runner.run()


async def bot(runner_args: RunnerArguments):
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
