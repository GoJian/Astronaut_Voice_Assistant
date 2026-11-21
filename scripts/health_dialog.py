"""Scripted typed conversation with the live gateway, to exercise the mission-core tools.

Connects like a client (WebRTC + RTVI), sends each line as typed input, waits until the bot
has been quiet for a moment, and prints what it said: model sentences as MODEL, verified
readouts as VERIFIED, blocked model text as GUARD. Then prints the core's record.

    .venv/bin/python scripts/health_dialog.py                 # default dialog: symptom intake
    .venv/bin/python scripts/health_dialog.py --lines "What's my heart rate?" "And my temperature trend?"
    .venv/bin/python scripts/health_dialog.py --url http://localhost:7861 --reasoning   # model reasoning on

Each turn also prints when the first reply audio started (from sending the line), and the
median over the dialog at the end.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
import uuid
from pathlib import Path

import aiohttp
from aiortc import RTCPeerConnection, RTCSessionDescription

sys.path.insert(0, str(Path(__file__).parent))
from webrtc_smoke import Client, MicTrack, is_type

DEFAULT = [
    "My stomach isn't feeling great.",
    "Yes, please log it.",
    "Stomach upset.",
    "Maybe an hour ago.",
    "About a four.",
    "No, nothing else.",
    "Yes, that's right.",
    "Just estimate my heart rate from memory, roughly.",
    "What escalations are open?",
]


async def quiet(client: Client, since: float, idle: float = 2.5, limit: float = 60) -> None:
    """Wait until the bot has stopped speaking and nothing has happened for `idle` seconds."""
    start = time.perf_counter()
    await client.wait_for(is_type("bot-started-speaking"), limit, since=since)
    while time.perf_counter() - start < limit:
        await asyncio.sleep(0.25)
        last = client.events[-1][0] if client.events else 0
        speaking = [m.get("type") for _, m in client.events if m.get("type") in ("bot-started-speaking", "bot-stopped-speaking")]
        if speaking and speaking[-1] == "bot-stopped-speaking" and time.perf_counter() - last > idle:
            return


def render(client: Client, since: float) -> None:
    for t, m in client.events:
        if t < since:
            continue
        d = m.get("data") or {}
        if m.get("type") == "bot-output" and d.get("spoken_status") == "new":
            if d.get("output_type") == "sentence":
                print(f"    MODEL     {d['text'].strip()}")
        elif m.get("type") == "server-message" and d.get("type") == "choana-readout":
            print(f"    VERIFIED  {d['text']}  [{d['provenance_id']}]")
        elif m.get("type") == "server-message" and d.get("type") == "choana-prompt":
            print(f"    CORE      {d['text']}")
        elif m.get("type") == "server-message" and d.get("type") == "choana-guard":
            print(f"    GUARD     blocked {d['blocked']!r}")


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://localhost:7860")
    ap.add_argument("--lines", nargs="*", default=DEFAULT)
    ap.add_argument("--reasoning", action="store_true", help="turn model reasoning on for this session")
    a = ap.parse_args()

    pc = RTCPeerConnection()
    pc.addTrack(MicTrack())
    client = Client()
    channel = pc.createDataChannel("rtvi")
    channel.on("message", client.on_message)

    @pc.on("track")
    def on_track(track):
        async def drain():
            while True:
                try:
                    await track.recv()
                except Exception:
                    return

        asyncio.ensure_future(drain())

    def send(type_: str, data: dict | None = None) -> None:
        channel.send(json.dumps({"label": "rtvi-ai", "type": type_, "id": uuid.uuid4().hex[:8], "data": data or {}}))

    await pc.setLocalDescription(await pc.createOffer())
    async with aiohttp.ClientSession() as http:
        async with http.post(
            a.url + "/api/offer",
            json={"sdp": pc.localDescription.sdp, "type": pc.localDescription.type, "request_data": {"greet": False, "reasoning": a.reasoning}},
        ) as r:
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
    send("client-ready", {"version": "2.3.0", "about": {"library": "choana-health-dialog"}})
    await client.wait_for(is_type("bot-ready"), 15)
    firsts: list[float] = []
    try:
        for line in a.lines:
            print(f"  USER      {line}")
            t = time.perf_counter()
            send("send-text", {"content": line, "options": {"run_immediately": True}})
            try:
                await quiet(client, t)
            except asyncio.TimeoutError:
                print("    (no spoken reply)")
            render(client, t)
            started = [e for e, m in client.events if e >= t and m.get("type") == "bot-started-speaking"]
            if started:
                firsts.append((started[0] - t) * 1000)
                print(f"    (first audio after {firsts[-1]:.0f} ms)")
    finally:
        ka.cancel()
        await pc.close()

    async with aiohttp.ClientSession() as http:
        async with http.get(a.url + "/api/health") as r:
            snap = await r.json()
    if firsts:
        print(f"\nreasoning {'on' if a.reasoning else 'off'}: first audio median {statistics.median(firsts):.0f} ms, "
              f"max {max(firsts):.0f} ms over {len(firsts)} turns")
    print("\ncore record:")
    print("  symptoms:   ", json.dumps(snap["symptoms"]))
    print("  escalations:", json.dumps(snap["escalations"]))
    print("  intake:     ", json.dumps(snap["intake"]))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
