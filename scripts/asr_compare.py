"""Compare streaming ASR backends on one test set: word errors, critical words, wait after speech.

    # make a synthetic set with Magpie TTS (writes WAVs and refs.jsonl into the folder)
    .venv/bin/python scripts/asr_compare.py --make-set data/asr_set --tts http://10.10.12.2:8001
    # score backends on it
    .venv/bin/python scripts/asr_compare.py data/asr_set \
        --nemotron ws://10.10.12.2:8080 --voxtral ws://10.10.13.2:8002/v1/realtime

A test set is a folder of 16 kHz mono int16 WAVs plus refs.jsonl, one line per file:
{"file": "...wav", "text": "reference transcript", "critical": ["can't", "breathe"]}.
Recorded sets (consented speakers, real headset) use the same format.

Each file is streamed at real-time pace in 20 ms frames, as the voice pipeline does.
"wait" is the time from the last audio frame to the final transcript: the part of
each turn the crew member waits for. Filler words (um, uh) are ignored in scoring.
A critical word counts as kept only if it appears in the hypothesis; negations
("can't", "not") are the reason for this column: dropping one inverts the meaning.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import re
import statistics
import time
import wave
from pathlib import Path

import numpy as np
import websockets

RATE = 16000
FRAME = 640  # bytes: 20 ms of int16
FILLERS = {"um", "uh", "er", "erm", "hmm", "ah", "mm"}

# Fictional crew phrases: negations, symptoms, vitals, numbers, hesitations.
PHRASES: list[tuple[str, list[str]]] = [
    ("I can't breathe very well.", ["can't", "breathe"]),
    ("Um, I, uh, I can't really catch my breath.", ["can't", "breath"]),
    ("My chest feels tight when I climb the ladder.", ["chest", "tight"]),
    ("What's my blood oxygen right now?", ["blood", "oxygen"]),
    ("Is my temperature going up?", ["temperature", "up"]),
    ("Has my heart rate been dropping since this morning?", ["heart", "rate", "dropping"]),
    ("I don't have a headache, but I feel dizzy.", ["don't", "headache", "dizzy"]),
    ("So, um, I was thinking, I'm not nauseous anymore.", ["not", "nauseous"]),
    ("Please log a headache for me.", ["log", "headache"]),
    ("Yes, go ahead and log it.", ["yes", "log"]),
    ("No, it started about two hours ago, not this morning.", ["no", "two", "hours", "not"]),
    ("The pain is about a six out of ten.", ["pain", "six", "ten"]),
    ("Measure my blood pressure.", ["measure", "blood", "pressure"]),
    ("I've been, um, vomiting twice since lunch.", ["vomiting", "twice"]),
    ("My vision is blurry in the left eye.", ["vision", "blurry", "left"]),
    ("Hey Choana, how far away is the Moon?", ["moon"]),
    ("It hurts when I breathe in deeply.", ["hurts", "breathe"]),
    ("I'm not feeling any chest pain.", ["not", "chest", "pain"]),
    ("Uh, my, my fingers are tingling and numb.", ["fingers", "tingling", "numb"]),
    ("It isn't getting better, it's getting worse.", ["isn't", "worse"]),
    ("My temperature was thirty eight point two an hour ago.", ["temperature", "thirty", "eight", "two"]),
    ("Stop.", ["stop"]),
]

ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _int_words(n: int) -> list[str]:
    if n < 20:
        return [ONES[n]]
    if n < 100:
        return [TENS[n // 10]] + ([ONES[n % 10]] if n % 10 else [])
    if n < 1000:
        rest = _int_words(n % 100) if n % 100 else []
        return [ONES[n // 100], "hundred"] + rest
    return [str(n)]


def words(text: str) -> list[str]:
    """Lowercase words, digits spelled out, punctuation and fillers dropped."""
    text = text.lower().replace("’", "'").replace("%", " percent")
    out: list[str] = []
    for tok in re.findall(r"[a-z']+|\d+(?:\.\d+)?", text):
        if tok[0].isdigit():
            whole, _, frac = tok.partition(".")
            out += _int_words(int(whole))
            if frac:
                out += ["point"] + [ONES[int(d)] for d in frac]
        else:
            tok = tok.strip("'")
            if tok and tok not in FILLERS:
                out.append(tok)
    return out


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[-1]


def read_wav(path: Path) -> bytes:
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == RATE and w.getnchannels() == 1 and w.getsampwidth() == 2, f"{path}: need 16 kHz mono int16"
        return w.readframes(w.getnframes())


async def pace(pcm: bytes, send) -> None:
    start = time.perf_counter()
    for i in range(0, len(pcm), FRAME):
        await send(pcm[i : i + FRAME])
        await asyncio.sleep(max(0.0, start + (i + FRAME) / (2 * RATE) - time.perf_counter()))


async def run_nemotron(url: str, pcm: bytes) -> tuple[str, float]:
    async with websockets.connect(url, max_size=None) as ws:
        assert json.loads(await ws.recv())["type"] == "ready"
        await pace(pcm, ws.send)
        t = time.perf_counter()
        await ws.send(json.dumps({"type": "finalize"}))
        async for m in ws:
            msg = json.loads(m)
            if msg["type"] == "final":
                return msg["text"], (time.perf_counter() - t) * 1000
    raise RuntimeError("no final")


async def run_voxtral(url: str, pcm: bytes, model: str) -> tuple[str, float]:
    async with websockets.connect(url, max_size=None) as ws:
        first = json.loads(await ws.recv())
        assert first["type"] == "session.created", first
        await ws.send(json.dumps({"type": "session.update", "model": model}))
        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
        deltas: list[str] = []

        async def send(chunk: bytes):
            await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(chunk).decode()}))

        async def reader():
            async for m in ws:
                msg = json.loads(m)
                if msg["type"] == "transcription.delta":
                    deltas.append(msg["delta"])
                elif msg["type"] == "transcription.done":
                    return msg.get("text", "".join(deltas))
                elif msg["type"] == "error":
                    raise RuntimeError(msg)
            return "".join(deltas)

        task = asyncio.create_task(reader())
        await pace(pcm, send)
        t = time.perf_counter()
        await ws.send(json.dumps({"type": "input_audio_buffer.commit", "final": True}))
        text = await task
        return text, (time.perf_counter() - t) * 1000


async def make_set(folder: Path, tts: str, voices: list[str]) -> None:
    import aiohttp

    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    async with aiohttp.ClientSession() as s:
        for vi, voice in enumerate(voices):
            for i, (text, critical) in enumerate(PHRASES):
                async with s.post(tts + "/v1/speech", json={"text": text, "voice": voice}) as r:
                    r.raise_for_status()
                    src_rate = int(r.headers["X-Sample-Rate"])
                    audio = np.frombuffer(await r.read(), dtype=np.int16).astype(np.float32)
                n = round(len(audio) * RATE / src_rate)
                spec = np.fft.rfft(audio)[: n // 2 + 1]  # band-limited FFT resample
                audio = np.fft.irfft(spec, n) * (n / len(audio))
                pad = np.zeros(int(0.3 * RATE), dtype=np.float32)
                audio = np.concatenate([pad, audio, pad])
                pcm = np.clip(audio, -32768, 32767).astype(np.int16).tobytes()
                name = f"{voice}_{i:02d}.wav"
                with wave.open(str(folder / name), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(RATE)
                    w.writeframes(pcm)
                lines.append(json.dumps({"file": name, "text": text, "critical": critical, "voice": voice}))
            print(f"{voice}: {len(PHRASES)} phrases")
    (folder / "refs.jsonl").write_text("\n".join(lines) + "\n")


async def compare(folder: Path, backends: dict[str, str], model: str, out: Path | None) -> None:
    refs = [json.loads(line) for line in (folder / "refs.jsonl").read_text().splitlines() if line.strip()]
    rows = []
    for ref in refs:
        pcm = read_wav(folder / ref["file"])
        for name, url in backends.items():
            try:
                if name == "voxtral":
                    hyp, wait = await run_voxtral(url, pcm, model)
                else:
                    hyp, wait = await run_nemotron(url, pcm)
            except Exception as e:  # noqa: BLE001 - one failure should not end the run
                hyp, wait = f"<error {e}>", float("nan")
            r, h = words(ref["text"]), words(hyp)
            crit = [words(c) for c in ref.get("critical", [])]
            missed = [" ".join(c) for c in crit if not all(w in h for w in c)]
            rows.append({"file": ref["file"], "backend": name, "ref": ref["text"], "hyp": hyp.strip(),
                         "errors": edit_distance(r, h), "ref_words": len(r), "critical": len(crit),
                         "missed": missed, "wait_ms": round(wait, 1)})
            flag = "  MISSED " + ", ".join(missed) if missed else ""
            print(f"{name:9s} {wait:6.0f} ms  {ref['file']:14s} {hyp.strip()!r}{flag}")
    print()
    print(f"{'backend':9s} {'WER':>6s} {'critical kept':>14s} {'wait p50':>9s} {'p90':>6s} {'max':>6s}")
    for name in backends:
        rs = [r for r in rows if r["backend"] == name]
        wer = sum(r["errors"] for r in rs) / max(1, sum(r["ref_words"] for r in rs))
        crit = sum(r["critical"] for r in rs)
        kept = crit - sum(len(r["missed"]) for r in rs)
        waits = sorted(r["wait_ms"] for r in rs if r["wait_ms"] == r["wait_ms"])
        p90 = waits[int(0.9 * (len(waits) - 1))] if waits else float("nan")
        print(f"{name:9s} {wer:6.1%} {kept:>6d}/{crit:<7d} {statistics.median(waits):7.0f}ms {p90:5.0f}ms {waits[-1]:5.0f}ms")
    if out:
        out.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        print(f"rows written to {out}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--make-set", action="store_true", help="synthesize the phrase set with Magpie TTS")
    p.add_argument("--tts", default="http://10.10.12.2:8001")
    p.add_argument("--voices", default="aria,john")
    p.add_argument("--nemotron", help="Choana ASR server, e.g. ws://10.10.12.2:8080")
    p.add_argument("--voxtral", help="vLLM realtime endpoint, e.g. ws://10.10.13.2:8002/v1/realtime")
    p.add_argument("--model", default="voxtral", help="served model name for --voxtral")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.make_set:
        asyncio.run(make_set(a.folder, a.tts, a.voices.split(",")))
        return
    backends = {k: v for k, v in (("nemotron", a.nemotron), ("voxtral", a.voxtral)) if v}
    asyncio.run(compare(a.folder, backends, a.model, a.out))


if __name__ == "__main__":
    main()
