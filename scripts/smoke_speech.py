"""Smoke test for the speech servers: streams a WAV through ASR, times TTS first audio.

    .venv/bin/python scripts/smoke_speech.py path/to/16k_mono.wav

ASR: sends the file in 20 ms frames at real-time pace, then finalizes, and
reports the final transcript and the finalize latency (the part a user waits for).
TTS: posts a few sentences and reports time to first audio byte and total time.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import wave

import aiohttp
import websockets


async def asr(url: str, wav_path: str) -> None:
    with wave.open(wav_path, "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, "need 16 kHz mono int16"
        pcm = w.readframes(w.getnframes())
    frame = 640  # 20 ms
    async with websockets.connect(url, max_size=None) as ws:
        assert json.loads(await ws.recv())["type"] == "ready"
        interims = 0

        async def reader():
            nonlocal interims
            async for m in ws:
                msg = json.loads(m)
                if msg["type"] == "interim":
                    interims += 1
                elif msg["type"] == "final":
                    return msg

        task = asyncio.create_task(reader())
        start = time.perf_counter()
        for i in range(0, len(pcm), frame):
            await ws.send(pcm[i : i + frame])
            await asyncio.sleep(max(0.0, start + (i + frame) / 32000 - time.perf_counter()))
        t = time.perf_counter()
        await ws.send(json.dumps({"type": "finalize"}))
        final = await task
        print(f"ASR  {len(pcm) / 32000:.1f}s audio, {interims} interim updates")
        print(f"ASR  finalize round trip {(time.perf_counter() - t) * 1000:.0f} ms (server {final['finalize_ms']} ms)")
        print(f"ASR  final: {final['text']!r}")


async def tts(url: str) -> None:
    texts = [
        "Copy that.",
        "Cabin pressure looks fine from what you told me, but I don't have verified readings yet.",
        "Sure. The Moon is about three hundred eighty four thousand kilometers away. Light covers that in just over a second.",
    ]
    async with aiohttp.ClientSession() as s:
        for text in texts:
            t = time.perf_counter()
            first = None
            n = 0
            async with s.post(url + "/v1/speech", json={"text": text}) as r:
                rate = int(r.headers["X-Sample-Rate"])
                async for chunk in r.content.iter_any():
                    first = first or time.perf_counter()
                    n += len(chunk)
            total = time.perf_counter() - t
            audio_s = n / 2 / rate
            print(f"TTS  first audio {(first - t) * 1000:5.0f} ms | total {total * 1000:5.0f} ms | {audio_s:.1f}s audio | {text[:50]!r}")


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("wav")
    p.add_argument("--asr", default="ws://localhost:8080")
    p.add_argument("--tts", default="http://localhost:8001")
    a = p.parse_args()
    await asr(a.asr, a.wav)
    await tts(a.tts)


if __name__ == "__main__":
    asyncio.run(main())
