"""Chunked Magpie TTS server: streams int16 PCM as each text chunk is synthesized.

Magpie in NeMo 3.0 returns audio per call, not per frame, so this server cuts the
text into chunks (short first chunk, then sentences; see chunking.py) and streams
each chunk's audio as soon as it is ready. Stopping the HTTP request (for example
on barge-in) stops synthesis of the remaining chunks.

Endpoints:
  POST /v1/speech  {"text": str, "voice": str = "aria", "language": "en",
                    "cfg": bool = true, "first_max": int = 48}
                   -> audio/L16 stream, mono, rate in the X-Sample-Rate header.
  GET  /v1/voices  -> {"voices": [...], "sample_rate": int}
  GET  /health
"""

from __future__ import annotations

import argparse
import asyncio
import time

import numpy as np
import torch
from aiohttp import web
from loguru import logger

from speech_server.chunking import chunk_for_tts

DEFAULT_MODEL = "nvidia/magpie_tts_multilingual_357m"
VOICES = {"john": 0, "sofia": 1, "aria": 2, "jason": 3, "leo": 4}
FADE_MS = 8  # tiny fades at chunk edges avoid clicks between chunks


class MagpieTTS:
    def __init__(self, model_name: str):
        from nemo.collections.tts.models import MagpieTTSModel

        logger.info(f"Loading {model_name}")
        self.model = MagpieTTSModel.from_pretrained(model_name).cuda().eval()
        self.sample_rate = int(getattr(self.model, "sample_rate", 22050))
        self._fade = np.linspace(0.0, 1.0, int(self.sample_rate * FADE_MS / 1000), dtype=np.float32)
        t = time.perf_counter()
        for text in ("Warming up.", "This sentence makes the model allocate memory for longer replies, once."):
            self.synthesize(text, "aria", "en", True)
        torch.cuda.empty_cache()
        logger.info(f"Warmup done in {(time.perf_counter() - t) * 1000:.0f} ms, rate {self.sample_rate} Hz")

    @torch.inference_mode()
    def synthesize(self, text: str, voice: str, language: str, cfg: bool) -> bytes:
        audio, length = self.model.do_tts(
            text, language=language, apply_TN=False, use_cfg=cfg, speaker_index=VOICES[voice]
        )
        n = int(length[0]) if length is not None else audio.shape[-1]
        pcm = audio[0, :n].float().cpu().numpy()
        f = min(len(self._fade), len(pcm) // 2)
        if f:
            pcm[:f] *= self._fade[:f]
            pcm[-f:] *= self._fade[:f][::-1]
        return (np.clip(pcm, -1.0, 1.0) * 32767).astype(np.int16).tobytes()


class TTSServer:
    def __init__(self, tts: MagpieTTS):
        self.tts = tts
        self.lock = asyncio.Lock()

    async def health(self, _request: web.Request) -> web.Response:
        return web.json_response({"status": "ok"})

    async def voices(self, _request: web.Request) -> web.Response:
        return web.json_response({"voices": list(VOICES), "sample_rate": self.tts.sample_rate})

    async def speech(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        voice = body.get("voice", "aria")
        if voice not in VOICES:
            raise web.HTTPBadRequest(text=f"unknown voice {voice!r}; choose from {list(VOICES)}")
        language = body.get("language", "en")
        cfg = bool(body.get("cfg", True))
        chunks = chunk_for_tts(body.get("text", ""), first_max=int(body.get("first_max", 48)))

        resp = web.StreamResponse(
            headers={"Content-Type": "audio/L16", "X-Sample-Rate": str(self.tts.sample_rate)}
        )
        await resp.prepare(request)
        t0 = time.perf_counter()
        first_ms = None
        for i, chunk in enumerate(chunks):
            if request.transport is None or request.transport.is_closing():
                logger.info(f"client went away; skipped {len(chunks) - i} chunk(s)")
                break
            async with self.lock:
                pcm = await asyncio.to_thread(self.tts.synthesize, chunk, voice, language, cfg)
            if first_ms is None:
                first_ms = (time.perf_counter() - t0) * 1000
            try:
                await resp.write(pcm)
            except (ConnectionResetError, RuntimeError):
                logger.info("client disconnected mid-stream")
                break
        total = (time.perf_counter() - t0) * 1000
        logger.info(f"{len(chunks)} chunk(s), first audio {first_ms or 0:.0f} ms, total {total:.0f} ms: {chunks[:1]}")
        try:
            await resp.write_eof()
        except (ConnectionResetError, RuntimeError):
            pass
        return resp


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--model", default=DEFAULT_MODEL)
    a = p.parse_args()
    server = TTSServer(MagpieTTS(a.model))
    app = web.Application()
    app.router.add_get("/health", server.health)
    app.router.add_get("/v1/voices", server.voices)
    app.router.add_post("/v1/speech", server.speech)
    web.run_app(app, host=a.host, port=a.port, print=lambda *_: logger.info(f"TTS listening on :{a.port}"))


if __name__ == "__main__":
    main()
