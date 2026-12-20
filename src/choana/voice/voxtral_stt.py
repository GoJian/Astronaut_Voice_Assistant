"""Pipecat STT service for Voxtral Realtime served by vLLM (/v1/realtime WebSocket). Lab F36.

Like NemotronSTTService, audio goes to the server only while the VAD reports speech
(plus a pre-roll), and each stretch of speech is one server session: Voxtral's realtime
sessions degrade when they run long (vLLM issue 39996), and a fresh one per utterance
keeps the server's work bounded. A connection is opened ahead of time so the next
utterance does not wait for the handshake. If speech resumes before the transcript is
final (a pause mid-sentence), the same session simply continues: a new session would
cut the word in progress and lose the words at its own start.

When the transcript is final. Voxtral emits one delta (often empty) per 80 ms of audio.
Delta n describes audio near n * 80 ms (it leads the audio by ~0.12 s), but arrives
~0.6 s after that audio was sent: that lag is the model's transcription delay (480 ms
by default, set in the model's tekken.json) plus compute. `transcription.done` comes
about 1 s after the last audio. So when the VAD reports the end of speech, the service
keeps streaming the live microphone audio (silence) until the delta count covers the
end of speech, then pushes the text as final and closes the session without waiting
for `done`. If the deltas stall, a timeout pushes what has arrived.

Protocol (vLLM realtime): server `session.created`; client `session.update {model}`,
`input_audio_buffer.commit` (start), `input_audio_buffer.append {audio: base64 PCM16
16 kHz mono}`, `input_audio_buffer.commit {final: true}`; server `transcription.delta
{delta}`, `transcription.done {text}`, `error {error}`.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import time
from collections import deque
from collections.abc import AsyncGenerator

import websockets
from loguru import logger
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InterimTranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.stt_service import STTService
from pipecat.utils.time import time_now_iso8601
from websockets.protocol import State

from choana.voice.nemotron_stt import SEGMENT_GAP_SECS, dedupe_boundary

SAMPLE_RATE = 16000
BYTES_PER_SEC = SAMPLE_RATE * 2
STEP_SECS = 0.08  # one Voxtral token per 80 ms of audio


def deltas_needed(audio_secs_at_speech_end: float, lead_secs: float, margin_secs: float) -> int:
    """Deltas after which the transcript covers speech ending `audio_secs_at_speech_end`
    into the session (delta n describes audio near n * 80 ms - lead)."""
    return math.ceil(round((audio_secs_at_speech_end + lead_secs + margin_secs) / STEP_SECS, 6))


class _Utterance:
    def __init__(self, ws):
        self.ws = ws
        self.sent_bytes = 0
        self.deltas = 0
        self.text = ""
        self.target: int | None = None  # deltas needed, set at end of speech
        self.covered = asyncio.Event()
        self.reader: asyncio.Task | None = None


class VoxtralSTTService(STTService):
    def __init__(
        self,
        *,
        url: str,
        model: str = "voxtral",
        lead_secs: float = 0.16,
        vad_stop_secs: float = 0.2,
        margin_secs: float = 0.16,
        final_timeout_secs: float = 1.5,
        preroll_secs: float = 0.6,
        **kwargs,
    ):
        super().__init__(sample_rate=SAMPLE_RATE, stt_ttfb_timeout=2.0, **kwargs)
        self._url = url
        self._model = model
        self._lead = lead_secs
        self._vad_stop = vad_stop_secs
        self._margin = margin_secs
        self._final_timeout = final_timeout_secs
        self._preroll: deque[bytes] = deque()
        self._preroll_bytes = 0
        self._preroll_max = int(preroll_secs * SAMPLE_RATE) * 2
        self._spare = None  # connection opened ahead for the next utterance
        self._spare_task: asyncio.Task | None = None
        self._utt: _Utterance | None = None
        self._finishing: asyncio.Task | None = None
        self.last_final_at: float | None = None
        self._last_final_text = ""

    def can_generate_metrics(self) -> bool:
        return True

    # --- lifecycle --------------------------------------------------------------
    async def setup(self, setup: FrameProcessorSetup):
        await super().setup(setup)
        self._open_spare()

    async def stop(self, frame: EndFrame):
        await super().stop(frame)
        await self._close_all()

    async def cancel(self, frame: CancelFrame):
        await super().cancel(frame)
        await self._close_all()

    async def _close_all(self):
        for task in (self._finishing, self._spare_task, self._utt.reader if self._utt else None):
            if task and not task.done():
                task.cancel()
        for ws in (self._spare, self._utt.ws if self._utt else None):
            if ws is not None:
                await self._close(ws)
        self._spare = self._utt = None

    @staticmethod
    async def _close(ws):
        try:
            await ws.close()
        except Exception as e:  # noqa: BLE001 - closing is best effort
            logger.debug(f"Voxtral close: {e}")

    def _open_spare(self):
        if self._spare_task is None or self._spare_task.done():
            self._spare_task = asyncio.get_running_loop().create_task(self._connect_spare())

    async def _connect_spare(self):
        try:
            ws = await websockets.connect(self._url, max_size=None, open_timeout=5)
            first = json.loads(await asyncio.wait_for(ws.recv(), 5))
            if first.get("type") != "session.created":
                raise RuntimeError(f"unexpected first message {first}")
            self._spare = ws
        except Exception as e:  # noqa: BLE001 - reported, retried at the next utterance
            self._spare = None
            await self.push_error(error_msg=f"Unable to connect to Voxtral at {self._url}: {e}", exception=e)

    async def _take_connection(self):
        if self._spare_task and not self._spare_task.done():
            await self._spare_task
        ws, self._spare = self._spare, None
        if ws is None or ws.state is not State.OPEN:
            await self._connect_spare()
            ws, self._spare = self._spare, None
        self._open_spare()
        return ws

    # --- audio in ---------------------------------------------------------------
    async def _send_audio(self, utt: _Utterance, audio: bytes):
        try:
            await utt.ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(audio).decode()}))
            utt.sent_bytes += len(audio)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"{self}: send failed: {e}")
            utt.covered.set()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        if self._utt is not None:
            await self._send_audio(self._utt, audio)  # speech, or the silence after it until covered
        else:
            self._preroll.append(audio)
            self._preroll_bytes += len(audio)
            while self._preroll_bytes > self._preroll_max and self._preroll:
                self._preroll_bytes -= len(self._preroll.popleft())
        yield None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, VADUserStartedSpeakingFrame):
            if self._utt is not None:  # speech resumed before the transcript was final
                self._resume(self._utt)
            else:
                await self._start_utterance()
        elif isinstance(frame, VADUserStoppedSpeakingFrame) and self._utt is not None and self._utt.target is None:
            utt = self._utt
            speech_end = max(0.0, utt.sent_bytes / BYTES_PER_SEC - self._vad_stop)
            utt.target = deltas_needed(speech_end, self._lead, self._margin)
            self.request_finalize()
            if utt.deltas >= utt.target:
                utt.covered.set()
            self._finishing = asyncio.get_running_loop().create_task(self._finish_when_covered(utt))

    async def _start_utterance(self):
        ws = await self._take_connection()
        if ws is None:
            return
        utt = _Utterance(ws)
        try:
            await ws.send(json.dumps({"type": "session.update", "model": self._model}))
            await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
        except Exception as e:  # noqa: BLE001
            logger.warning(f"{self}: session start failed: {e}")
            return
        utt.reader = asyncio.get_running_loop().create_task(self._read(utt))
        self._utt = utt
        if self._preroll:
            await self._send_audio(utt, b"".join(self._preroll))
        self._preroll.clear()
        self._preroll_bytes = 0

    # --- transcripts out --------------------------------------------------------
    async def _read(self, utt: _Utterance):
        try:
            async for message in utt.ws:
                msg = json.loads(message)
                kind = msg.get("type")
                if kind == "transcription.delta":
                    utt.deltas += 1
                    if msg.get("delta"):
                        utt.text += msg["delta"]
                        if utt.text.strip() and utt.target is None:
                            await self.push_frame(InterimTranscriptionFrame(utt.text.strip(), self._user_id, time_now_iso8601()))
                    if utt.target is not None and utt.deltas >= utt.target:
                        utt.covered.set()
                elif kind == "transcription.done":
                    utt.text = msg.get("text") or utt.text
                    break
                elif kind == "error":
                    logger.warning(f"{self}: server error {msg.get('error')}")
                    break
        except Exception as e:  # noqa: BLE001 - a dropped connection ends this utterance only
            logger.warning(f"{self}: receive failed: {e}")
        finally:
            utt.covered.set()

    async def _finish_when_covered(self, utt: _Utterance):
        t = time.perf_counter()
        try:
            await asyncio.wait_for(utt.covered.wait(), self._final_timeout)
        except TimeoutError:
            logger.warning(f"{self}: deltas stalled ({utt.deltas}/{utt.target}); using the text so far")
        if self._utt is utt:
            await self._push_final(utt, (time.perf_counter() - t) * 1000)

    def _resume(self, utt: _Utterance):
        """Keep the session going: the audio never stopped flowing to it."""
        if self._finishing and not self._finishing.done():
            self._finishing.cancel()
        utt.target = None
        utt.covered.clear()

    async def _push_final(self, utt: _Utterance, wait_ms: float):
        self._utt = None
        self.confirm_finalize()
        text = utt.text.strip()
        now = time.time()
        if text and self.last_final_at and now - self.last_final_at < SEGMENT_GAP_SECS:
            text = dedupe_boundary(self._last_final_text, text)
        self.last_final_at = now
        if text:
            self._last_final_text = text
        logger.debug(f"{self}: final ({wait_ms:.0f} ms after end of speech, {utt.deltas}/{utt.target} deltas): {text!r}")
        if text:
            await self._push_transcription_runs([(None, text)], finalized=True)
        # Close the server session in the background; its `done` is no longer needed.
        if utt.reader and not utt.reader.done():
            utt.reader.cancel()
        asyncio.get_running_loop().create_task(self._close(utt.ws))
