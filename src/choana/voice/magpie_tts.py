"""Pipecat TTS service for the Choana Magpie server (speech_server/tts_server.py).

The server streams int16 PCM while Magpie is still generating (~130 ms to first
audio). This client forwards the bytes as audio frames in ~40 ms pieces.
Cancelling the generator (barge-in) closes the HTTP request, which aborts
generation on the server within one decoder step. The first clause of each reply
is sent early (FirstClauseAggregator) so TTS does not wait for a full sentence.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator

import aiohttp
from loguru import logger

from pipecat.frames.frames import ErrorFrame, Frame, TTSAudioRawFrame
from pipecat.services.tts_service import TTSService

from choana.voice.text_aggregation import FirstClauseAggregator

MAGPIE_SAMPLE_RATE = 22050


class MagpieTTSService(TTSService):
    def __init__(
        self,
        *,
        url: str = "http://localhost:8001",
        voice: str = "aria",
        use_cfg: bool = True,
        first_max_chars: int = 48,
        early_first_clause: bool = True,
        **kwargs,
    ):
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            sample_rate=MAGPIE_SAMPLE_RATE,
            **kwargs,
        )
        self._url = url.rstrip("/") + "/v1/speech"
        self._voice = voice
        self._use_cfg = use_cfg
        self._first_max = first_max_chars
        self._session: aiohttp.ClientSession | None = None
        self._piece = int(MAGPIE_SAMPLE_RATE * 0.04) * 2  # 40 ms of int16 audio
        if early_first_clause:
            # Pipecat 1.16 has no constructor hook for the aggregator; replace the
            # default SimpleTextAggregator (pinned version, see pyproject.toml).
            self._text_aggregator = FirstClauseAggregator(
                aggregation_type=self._text_aggregator.aggregation_type,
                language=self._text_aggregator.language,
            )

    def can_generate_metrics(self) -> bool:
        return True

    def set_voice_name(self, voice: str) -> None:
        """Switch the Magpie voice for subsequent utterances."""
        self._voice = voice

    async def _http(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60, sock_connect=3))
        return self._session

    async def cleanup(self):
        if self._session and not self._session.closed:
            await self._session.close()
        await super().cleanup()

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        if not text.strip():
            yield None
            return
        payload = {"text": text, "voice": self._voice, "cfg": self._use_cfg, "first_max": self._first_max}
        try:
            await self.start_tts_usage_metrics(text)
            session = await self._http()
            async with session.post(self._url, json=payload) as resp:
                if resp.status != 200:
                    yield ErrorFrame(error=f"Magpie TTS HTTP {resp.status}: {await resp.text()}")
                    return
                rate = int(resp.headers.get("X-Sample-Rate", MAGPIE_SAMPLE_RATE))
                buf = b""
                async for data in resp.content.iter_any():
                    buf += data
                    while len(buf) >= self._piece:
                        await self.stop_ttfb_metrics()
                        piece, buf = buf[: self._piece], buf[self._piece :]
                        yield TTSAudioRawFrame(audio=piece, sample_rate=rate, num_channels=1, context_id=context_id)
                if len(buf) >= 2:
                    buf = buf[: len(buf) - (len(buf) % 2)]
                    yield TTSAudioRawFrame(audio=buf, sample_rate=rate, num_channels=1, context_id=context_id)
        except aiohttp.ClientError as e:
            logger.error(f"{self}: {e}")
            yield ErrorFrame(error=f"Magpie TTS unavailable: {e}")
        finally:
            await self.stop_ttfb_metrics()
