import asyncio
import json
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("pipecat")

from pipecat.frames.frames import (  # noqa: E402
    BotStartedSpeakingFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    UserStoppedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)

from choana.voice.latency import TurnLatencyObserver  # noqa: E402


def push(obs, frame):
    asyncio.run(obs.on_push_frame(SimpleNamespace(frame=frame)))


def tts_frame():
    return TTSAudioRawFrame(audio=b"\0\0" * 160, sample_rate=16000, num_channels=1)


def test_records_stages_in_order(tmp_path):
    rows = []

    async def on_turn(row):
        rows.append(row)

    obs = TurnLatencyObserver(tmp_path / "lat.jsonl", "t", on_turn=on_turn)
    push(obs, VADUserStoppedSpeakingFrame(stop_secs=0.2, timestamp=time.time()))
    push(obs, TranscriptionFrame("hello", "u", "now", finalized=True))
    push(obs, UserStoppedSpeakingFrame())
    push(obs, LLMTextFrame("Hi"))
    push(obs, tts_frame())
    push(obs, BotStartedSpeakingFrame())
    assert len(rows) == 1
    r = rows[0]
    assert r["vad_stop_ms"] <= r["stt_final_ms"] <= r["turn_end_ms"] <= r["llm_first_ms"] <= r["tts_first_ms"] <= r["bot_speaking_ms"]
    assert json.loads((tmp_path / "lat.jsonl").read_text())["user_text"] == "hello"


def test_stale_reply_audio_before_turn_end_is_ignored(tmp_path):
    rows = []

    async def on_turn(row):
        rows.append(row)

    obs = TurnLatencyObserver(tmp_path / "lat.jsonl", on_turn=on_turn)
    push(obs, VADUserStoppedSpeakingFrame(stop_secs=0.2, timestamp=time.time()))
    push(obs, tts_frame())  # leftover audio from an interrupted earlier reply
    push(obs, BotStartedSpeakingFrame())  # ditto: must not close this turn
    assert rows == []
    push(obs, UserStoppedSpeakingFrame())
    push(obs, LLMTextFrame("Answer"))
    push(obs, tts_frame())
    push(obs, BotStartedSpeakingFrame())
    assert len(rows) == 1 and rows[0]["tts_first_ms"] >= rows[0]["llm_first_ms"]


def test_mid_turn_pause_measures_from_the_last_segment(tmp_path):
    rows = []

    async def on_turn(row):
        rows.append(row)

    obs = TurnLatencyObserver(tmp_path / "lat.jsonl", on_turn=on_turn)
    t = time.time()
    push(obs, VADUserStoppedSpeakingFrame(stop_secs=0.2, timestamp=t - 3.0))  # "...I was wondering" (pause)
    push(obs, TranscriptionFrame("I was wondering", "u", "now", finalized=True))
    push(obs, VADUserStoppedSpeakingFrame(stop_secs=0.2, timestamp=t))  # "...how to stay calm?"
    push(obs, TranscriptionFrame("how to stay calm", "u", "now", finalized=True))
    push(obs, UserStoppedSpeakingFrame())
    push(obs, LLMTextFrame("Breathe"))
    push(obs, tts_frame())
    push(obs, BotStartedSpeakingFrame())
    r = rows[0]
    assert r["user_text"] == "I was wondering how to stay calm"
    assert 150 <= r["stt_final_ms"] < 1500  # measured from the second segment, not 3 s earlier
