"""Pipecat STT service for the Choana streaming ASR server (speech_server/asr_server.py).

Audio is streamed to the server only while the VAD reports speech, preceded by a
short pre-roll so the first syllable is not clipped. When the VAD reports the end
of speech, the service asks the server to finalize the segment and pushes the
final transcript. This bounds server-side work to one utterance and keeps an
always-open microphone from accumulating unbounded audio.
"""

from __future__ import annotations

import json
import time
from collections import deque
from collections.abc import AsyncGenerator

from loguru import logger
from websockets.protocol import State

from pipecat.frames.frames import (
    CancelFrame,
    Frame,
    InterimTranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.stt_service import WebsocketSTTService
from pipecat.utils.time import time_now_iso8601

SAMPLE_RATE = 16000
SEGMENT_GAP_SECS = 1.5  # segments closer than this belong to one stretch of speech


def _norm(word: str) -> str:
    return "".join(ch for ch in word.lower() if ch.isalnum() or ch == "'")


def dedupe_boundary(prev: str, new: str) -> str:
    """Drop a word duplicated across a VAD segment boundary.

    When the VAD splits speech inside a weak word ("spacewalk, I | I was
    wondering"), the word's tail reaches both the finalized first segment and the
    next segment's pre-roll, and ASR transcribes it twice. If the new segment
    starts with the word the previous one ended on, drop it from the new segment.
    """
    prev_words, new_words = prev.split(), new.split()
    if not prev_words or len(new_words) < 2:
        return new
    if _norm(prev_words[-1]) and _norm(prev_words[-1]) == _norm(new_words[0]):
        return " ".join(new_words[1:])
    return new


class NemotronSTTService(WebsocketSTTService):
    def __init__(self, *, url: str = "ws://localhost:8080", preroll_secs: float = 0.6, **kwargs):
        super().__init__(sample_rate=SAMPLE_RATE, stt_ttfb_timeout=1.0, **kwargs)
        self._url = url
        self._preroll: deque[bytes] = deque()
        self._preroll_bytes = 0
        self._preroll_max = int(preroll_secs * SAMPLE_RATE) * 2
        self._speaking = False
        self._receive_task = None
        self.last_final_at: float | None = None  # wall clock, for latency accounting
        self._last_final_text = ""

    def can_generate_metrics(self) -> bool:
        return True

    # --- lifecycle --------------------------------------------------------------
    async def setup(self, setup: FrameProcessorSetup):
        await super().setup(setup)
        await self._connect()

    async def cancel(self, frame: CancelFrame):
        await super().cancel(frame)
        await self._disconnect()

    async def _connect(self):
        await self._connect_websocket()
        await super()._connect()
        if not self._receive_task:
            self._receive_task = self.create_task(self._receive_task_handler(self._report_error))

    async def _disconnect(self):
        await super()._disconnect()
        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None
        await self._disconnect_websocket()

    async def _connect_websocket(self):
        try:
            if self._websocket and self._websocket.state is State.OPEN:
                return
            self._websocket = await self._websocket_connect(self._url, max_size=None)
            await self._call_event_handler("on_connected")
            logger.debug(f"{self}: connected to {self._url}")
        except Exception as e:
            self._websocket = None
            await self.push_error(error_msg=f"Unable to connect to ASR at {self._url}: {e}", exception=e)

    async def _disconnect_websocket(self):
        try:
            if self._websocket:
                await self._websocket.close()
        finally:
            self._websocket = None
            await self._call_event_handler("on_disconnected")

    # --- audio in ---------------------------------------------------------------
    async def _send(self, payload: bytes | str):
        if self._websocket and self._websocket.state is State.OPEN:
            try:
                await self._websocket.send(payload)
            except Exception as e:
                logger.warning(f"{self}: send failed: {e}")

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        if self._speaking:
            await self._send(audio)
        else:
            self._preroll.append(audio)
            self._preroll_bytes += len(audio)
            while self._preroll_bytes > self._preroll_max and self._preroll:
                self._preroll_bytes -= len(self._preroll.popleft())
        yield None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, VADUserStartedSpeakingFrame) and not self._speaking:
            self._speaking = True
            if self._preroll:
                await self._send(b"".join(self._preroll))
            self._preroll.clear()
            self._preroll_bytes = 0
        elif isinstance(frame, VADUserStoppedSpeakingFrame) and self._speaking:
            self._speaking = False
            self.request_finalize()
            await self._send(json.dumps({"type": "finalize"}))

    # --- transcripts out --------------------------------------------------------
    async def _receive_messages(self):
        async for message in self._websocket:
            msg = json.loads(message)
            kind = msg.get("type")
            if kind == "interim" and msg.get("text"):
                await self.push_frame(
                    InterimTranscriptionFrame(msg["text"], self._user_id, time_now_iso8601())
                )
            elif kind == "final":
                self.confirm_finalize()
                now = time.time()
                text = msg.get("text", "").strip()
                if self.last_final_at and now - self.last_final_at < SEGMENT_GAP_SECS:
                    text = dedupe_boundary(self._last_final_text, text)
                self.last_final_at = now
                if text:
                    self._last_final_text = text
                logger.debug(f"{self}: final ({msg.get('finalize_ms')} ms): {text!r}")
                if text:
                    await self._push_transcription_runs([(None, text)], finalized=True)
