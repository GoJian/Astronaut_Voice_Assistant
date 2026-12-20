"""End-to-end test of the Choana gateway's client contract, without a browser.

Connects to the gateway over WebRTC exactly as a web or native client does
(POST /api/offer, audio track, RTVI data channel) and checks:

  1. greeting       bot-ready, a choana-session message, and a spoken greeting
  2. spoken turn    a WAV is sent as microphone audio -> final user transcript,
                    bot output, a choana-latency message, and returned audio
  3. typed turn     RTVI send-text -> bot output
  4. STOP           client-message "stop" during a long answer -> bot stops;
                    reports stop-to-silence time (server events, as seen by the client)
  5. voice switch   client-message "set-voice" -> choana-voice confirmation

    .venv/bin/python scripts/webrtc_smoke.py --url http://localhost:7860 --wav question.wav

Exit status 0 only if every check passes.
"""

from __future__ import annotations

import argparse
import asyncio
import fractions
import json
import sys
import time
import uuid
import wave

import aiohttp
import numpy as np
from aiortc import MediaStreamTrack, RTCPeerConnection, RTCSessionDescription
from av import AudioFrame

RATE = 16000
FRAME = 320  # 20 ms


class MicTrack(MediaStreamTrack):
    """Sends silence, or a queued utterance when one is played."""

    kind = "audio"

    def __init__(self):
        super().__init__()
        self._pts = 0
        self._queue = np.zeros(0, dtype=np.int16)
        self._start = None

    def play(self, pcm: np.ndarray) -> None:
        tail = np.zeros(int(RATE * 1.5), dtype=np.int16)  # trailing silence ends the turn
        self._queue = np.concatenate([self._queue, pcm, tail])

    async def recv(self) -> AudioFrame:
        if self._start is None:
            self._start = time.time()
        # Pace frames in real time.
        wait = self._start + self._pts / RATE - time.time()
        if wait > 0:
            await asyncio.sleep(wait)
        chunk, self._queue = self._queue[:FRAME], self._queue[FRAME:]
        if len(chunk) < FRAME:
            chunk = np.concatenate([chunk, np.zeros(FRAME - len(chunk), dtype=np.int16)])
        frame = AudioFrame.from_ndarray(chunk.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = RATE
        frame.pts = self._pts
        frame.time_base = fractions.Fraction(1, RATE)
        self._pts += FRAME
        return frame


class Client:
    def __init__(self):
        self.events: list[tuple[float, dict]] = []
        self.audio_bytes = 0
        self.audio_peak = 0
        self.loud_frames = 0  # frames with RMS above -40 dBFS
        self.frame_info = ""
        self._waiters: list[tuple[callable, asyncio.Future]] = []

    def on_message(self, raw: str) -> None:
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            return
        if msg.get("label") != "rtvi-ai":
            return
        now = time.perf_counter()
        self.events.append((now, msg))
        if getattr(self, "show_output", False) and msg.get("type") == "bot-output":
            print("    bot-output", json.dumps(msg.get("data")))
        for pred, fut in list(self._waiters):
            if not fut.done() and pred(msg):
                fut.set_result((now, msg))

    async def wait_for(self, pred, timeout: float, since: float = 0.0):
        for t, m in self.events:
            if t >= since and pred(m):
                return t, m
        fut = asyncio.get_running_loop().create_future()
        self._waiters.append((pred, fut))
        try:
            return await asyncio.wait_for(fut, timeout)
        finally:
            self._waiters.remove((pred, fut))


def is_type(t: str, **data):
    def pred(m):
        if m.get("type") != t:
            return False
        d = m.get("data") or {}
        return all(d.get(k) == v for k, v in data.items())

    return pred


def server_msg(kind: str):
    return lambda m: m.get("type") == "server-message" and (m.get("data") or {}).get("type") == kind


def load_wav(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        rate, ch = w.getframerate(), w.getnchannels()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1).astype(np.int16)
    if rate != RATE:
        x = np.linspace(0, len(pcm), int(len(pcm) * RATE / rate), endpoint=False)
        pcm = np.interp(x, np.arange(len(pcm)), pcm).astype(np.int16)
    return pcm


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://localhost:7860")
    ap.add_argument("--wav", required=True, help="a spoken question (any rate, mono or stereo)")
    ap.add_argument("--show-output", action="store_true", help="print every bot-output message")
    ap.add_argument("--asr", default="nemotron", help="speech recognizer for the session: nemotron | voxtral")
    ap.add_argument("--llm", default="lightning", help="language model for the session: lightning | super | qwen-flash | gemma4")
    a = ap.parse_args()

    results: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, ok, detail))
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}")

    pc = RTCPeerConnection()
    mic = MicTrack()
    pc.addTrack(mic)
    client = Client()
    client.show_output = a.show_output
    channel = pc.createDataChannel("rtvi")
    channel.on("message", client.on_message)

    @pc.on("track")
    def on_track(track):
        async def drain():
            while True:
                try:
                    frame = await track.recv()
                except Exception:
                    return
                client.audio_bytes += frame.samples * 2
                pcm = frame.to_ndarray().astype(np.float32)
                if not client.frame_info:
                    client.frame_info = f"{frame.format.name} {frame.layout.name} {frame.sample_rate} Hz, shape {pcm.shape}"
                client.audio_peak = max(client.audio_peak, int(np.abs(pcm).max()))
                if np.sqrt(np.mean(pcm**2)) > 327:
                    client.loud_frames += 1

        asyncio.ensure_future(drain())

    def send(type_: str, data: dict | None = None) -> None:
        channel.send(json.dumps({"label": "rtvi-ai", "type": type_, "id": uuid.uuid4().hex[:8], "data": data or {}}))

    await pc.setLocalDescription(await pc.createOffer())
    async with aiohttp.ClientSession() as http:
        async with http.post(
            a.url + "/api/offer",
            json={"sdp": pc.localDescription.sdp, "type": pc.localDescription.type, "request_data": {"voice": "aria", "asr": a.asr, "llm": a.llm}},
        ) as r:
            if r.status != 200:
                print(f"offer failed: HTTP {r.status} {await r.text()}")
                return 1
            answer = await r.json()
    await pc.setRemoteDescription(RTCSessionDescription(sdp=answer["sdp"], type=answer["type"]))

    opened = asyncio.Event()
    channel.on("open", opened.set)
    await asyncio.wait_for(opened.wait(), 10)

    async def keepalive():
        while channel.readyState == "open":
            channel.send(f"ping: {time.time()}")
            await asyncio.sleep(1)

    ka = asyncio.ensure_future(keepalive())
    send("client-ready", {"version": "2.3.0", "about": {"library": "choana-webrtc-smoke"}})

    try:
        print("1. greeting")
        _, ready = await client.wait_for(is_type("bot-ready"), 15)
        check("bot-ready", True, f"protocol {ready['data'].get('version')}")
        _, sess = await client.wait_for(server_msg("choana-session"), 10)
        check("choana-session", True, f"session {sess['data'].get('session_id')}, voice {sess['data'].get('voice')}")
        await client.wait_for(is_type("bot-started-speaking"), 20)
        t_stop, _ = await client.wait_for(is_type("bot-stopped-speaking"), 30)
        check("spoken greeting", client.audio_bytes > 0, f"{client.audio_bytes} bytes of bot audio received")
        check(
            "greeting is audible",
            client.loud_frames > 10,
            f"{client.loud_frames} frames above -40 dBFS, peak {client.audio_peak}; {client.frame_info}",
        )

        print("2. spoken turn")
        audio_before = client.audio_bytes
        t0 = time.perf_counter()
        mic.play(load_wav(a.wav))
        _, tr = await client.wait_for(is_type("user-transcription", final=True), 30, since=t0)
        check("final user transcript", bool(tr["data"].get("text")), repr(tr["data"].get("text")))
        _, out = await client.wait_for(is_type("bot-output"), 30, since=t0)
        check("bot output", bool(out["data"].get("text")), repr(out["data"].get("text"))[:80])
        _, lat = await client.wait_for(server_msg("choana-latency"), 30, since=t0)
        check("choana-latency", "bot_speaking_ms" in lat["data"], f"server V2V {lat['data'].get('bot_speaking_ms')} ms")
        await client.wait_for(is_type("bot-stopped-speaking"), 60, since=t0)
        check("reply audio", client.audio_bytes > audio_before, f"{client.audio_bytes - audio_before} bytes")

        print("3. typed turn")
        t1 = time.perf_counter()
        send("send-text", {"content": "Reply with one short sentence: what is two plus two?", "options": {"run_immediately": True}})
        _, out = await client.wait_for(is_type("bot-output"), 30, since=t1)
        check("typed input answered", bool(out["data"].get("text")), repr(out["data"].get("text"))[:80])
        await client.wait_for(is_type("bot-stopped-speaking"), 60, since=t1)

        print("4. STOP")
        t2 = time.perf_counter()
        send("send-text", {"content": "Tell me, in about six sentences, the history of the International Space Station.", "options": {"run_immediately": True}})
        t_speak, _ = await client.wait_for(is_type("bot-started-speaking"), 30, since=t2)
        await asyncio.sleep(1.0)
        t_cmd = time.perf_counter()
        send("client-message", {"t": "stop", "d": {}})
        t_quiet, _ = await client.wait_for(is_type("bot-stopped-speaking"), 10, since=t_cmd)
        stop_ms = (t_quiet - t_cmd) * 1000
        check("stop silences the bot", stop_ms < 1000, f"stop -> bot-stopped-speaking {stop_ms:.0f} ms")

        print("5. voice switch")
        t3 = time.perf_counter()
        send("client-message", {"t": "set-voice", "d": {"voice": "leo"}})
        _, v = await client.wait_for(server_msg("choana-voice"), 10, since=t3)
        check("set-voice confirmed", v["data"].get("voice") == "leo", f"voice {v['data'].get('voice')}")
        if sess["data"].get("health"):
            print("6. verified readout (mission core)")
            t4 = time.perf_counter()
            send("send-text", {"content": "What's my blood oxygen right now?", "options": {"run_immediately": True}})
            _, ro = await client.wait_for(server_msg("choana-readout"), 30, since=t4)
            check("choana-readout", bool(ro["data"].get("provenance_id")), repr(ro["data"].get("text"))[:90])
            _, out = await client.wait_for(is_type("bot-output", output_type="verified"), 30, since=t4)
            check("readout spoken verbatim", out["data"].get("text") == ro["data"].get("text"), "")
            await client.wait_for(is_type("bot-stopped-speaking"), 60, since=t4)
            spoken = [m["data"]["text"] for t, m in client.events if t >= t4 and m.get("type") == "bot-output"
                      and m["data"].get("output_type") == "sentence" and m["data"].get("spoken_status") == "new"]
            check("model added no values", not any(c.isdigit() for c in " ".join(spoken)), repr(spoken)[:90])
    except asyncio.TimeoutError:
        seen = [m.get("type") for _, m in client.events[-12:]]
        check("timed out waiting for an event", False, f"last events: {seen}")
    finally:
        ka.cancel()
        await pc.close()

    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
