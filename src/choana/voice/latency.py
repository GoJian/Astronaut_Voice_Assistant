"""Per-turn latency accounting for the voice loop.

Records wall-clock timestamps of each stage of a turn and appends one JSON line
per turn. The reference point is the estimated end of the user's speech: the
VAD stop time minus the VAD's stop_secs (the silence it waited for).

Stages (milliseconds after end of speech):
  vad_stop      VAD decided speech stopped (== stop_secs by construction)
  stt_final     final transcript arrived from the ASR server
  turn_end      turn strategy (Smart Turn) closed the user's turn
  llm_first     first LLM text token
  tts_first     first synthesized audio frame
  bot_speaking  output transport started playing (server side; excludes the
                WebRTC/jitter-buffer delay to the listener's ear)
"""

from __future__ import annotations

import json
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

from loguru import logger

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    InterruptionFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed

STAGES = ["vad_stop", "stt_final", "turn_end", "llm_first", "tts_first", "bot_speaking"]


class TurnLatencyObserver(BaseObserver):
    def __init__(
        self,
        path: str | Path,
        run_label: str = "",
        on_turn: Callable[[dict], Awaitable[None]] | None = None,
    ):
        super().__init__()
        self._on_turn = on_turn
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._label = run_label
        self.extra: dict = {}  # written into every row, e.g. {"reasoning": False}
        self._seen: set[int] = set()
        self._turn = 0
        self._reset()

    def _reset(self):
        self._speech_end: float | None = None
        self._marks: dict[str, float] = {}
        self._text = ""
        self._interrupted = False

    def _mark(self, stage: str, at: float | None = None):
        if self._speech_end is None or stage in self._marks:
            return
        # Reply-side stages count only after the user's turn closed: audio or text
        # still draining from an interrupted earlier reply must not be attributed
        # to this turn (2026-11-19 WebRTC smoke test: tts_first < llm_first).
        if stage in ("llm_first", "tts_first", "bot_speaking") and "turn_end" not in self._marks:
            return
        self._marks[stage] = (at or time.time()) - self._speech_end

    async def on_push_frame(self, data: FramePushed):
        frame = data.frame
        if frame.id in self._seen:
            return
        self._seen.add(frame.id)
        if len(self._seen) > 50_000:
            self._seen.clear()

        if isinstance(frame, VADUserStartedSpeakingFrame):
            if self._speech_end is not None and "bot_speaking" not in self._marks:
                self._interrupted = True  # user spoke again before the bot answered
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            if self._speech_end is None or "bot_speaking" in self._marks:
                self._reset()
            # A later pause in the same open turn moves the reference point; marks
            # from the earlier segment would be stale, so clear them (keep the text).
            self._speech_end = frame.timestamp - frame.stop_secs
            self._marks = {}
            self._mark("vad_stop", frame.timestamp)
        elif isinstance(frame, TranscriptionFrame) and frame.finalized:
            self._text = (self._text + " " + frame.text).strip()
            self._mark("stt_final")
        elif isinstance(frame, UserStoppedSpeakingFrame):
            self._mark("turn_end")
        elif isinstance(frame, LLMTextFrame):
            self._mark("llm_first")
        elif isinstance(frame, TTSAudioRawFrame):
            self._mark("tts_first")
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._mark("bot_speaking")
            if "bot_speaking" in self._marks:
                await self._emit()
        elif isinstance(frame, InterruptionFrame):
            self._interrupted = True

    async def _emit(self):
        if self._speech_end is None:
            return
        self._turn += 1
        row = {
            "label": self._label,
            "turn": self._turn,
            "ts": round(self._speech_end, 3),
            "user_text": self._text,
            "interrupted_before_reply": self._interrupted,
            **self.extra,
            **{f"{s}_ms": round(self._marks[s] * 1000) for s in STAGES if s in self._marks},
        }
        with self._path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        parts = " ".join(f"{s}={row[f'{s}_ms']}" for s in STAGES if f"{s}_ms" in row)
        logger.info(f"LATENCY turn {self._turn}: {parts} | {self._text!r}")
        self._speech_end = None
        if self._on_turn is not None:
            try:
                await self._on_turn(row)
            except Exception as e:  # reporting must never break the voice loop
                logger.warning(f"latency callback failed: {e}")
