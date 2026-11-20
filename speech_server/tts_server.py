"""Magpie TTS server: streams int16 PCM while the audio is being generated.

Default (stream=true): frame-level streaming (magpie_stream.py). The whole text
goes to Magpie in one call for natural prosody, and audio is decoded and sent
every few codec frames, so time to first audio is ~130 ms on a DGX Spark
whatever the text length. Closing the HTTP request (barge-in) aborts generation
within one decoder step.

Fallback (stream=false): the text is cut into chunks (chunking.py) and each
chunk is synthesized whole before it is sent.

Endpoints:
  POST /v1/speech  {"text": str, "voice": str = "aria", "language": "en",
                    "cfg": bool = true, "stream": bool = true, "first_max": int = 48}
                   -> audio/L16 stream, mono, rate in the X-Sample-Rate header.
  GET  /v1/voices  -> {"voices": [...], "sample_rate": int}
  GET  /health
"""

from __future__ import annotations

import argparse
import asyncio
import threading
import time

import numpy as np
import torch
from aiohttp import web
from loguru import logger

from speech_server.chunking import chunk_for_tts, normalize_for_speech
from speech_server.magpie_stream import StreamingMagpie

DEFAULT_MODEL = "nvidia/magpie_tts_multilingual_357m"
# Voice name -> baked speaker index. The checkpoint's own speakers.json is the source of
# truth (read at startup by load_speaker_map); this fallback was checked against it.
# NeMo's voice-agent example uses a different order (John 0, Sofia 1, Aria 2, ...) that
# does NOT match this checkpoint: with it, "aria" played John's voice.
VOICES = {"aria": 0, "jason": 1, "john": 2, "leo": 3, "sofia": 4}


def load_speaker_map(model_name: str) -> dict[str, int] | None:
    """Read {name: index} from the speakers.json packed inside the .nemo checkpoint."""
    import json
    import tarfile

    from huggingface_hub import hf_hub_download

    try:
        path = hf_hub_download(model_name, model_name.split("/")[-1] + ".nemo")
        with tarfile.open(path) as tar:
            member = next(m for m in tar.getmembers() if m.name.endswith("speakers.json"))
            raw = json.load(tar.extractfile(member))
        return {name.lower(): int(idx) for name, idx in raw.items()}
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Could not read the checkpoint's speaker map ({e}); using the built-in one")
        return None
FADE_MS = 8  # tiny fades at chunk edges avoid clicks between chunks


class MagpieTTS:
    def __init__(self, model_name: str):
        from nemo.collections.tts.models import MagpieTTSModel

        logger.info(f"Loading {model_name}")
        speakers = load_speaker_map(model_name)
        if speakers:
            if speakers != VOICES:
                logger.warning(f"Checkpoint speaker map {speakers} differs from the built-in {VOICES}; using the checkpoint's")
            VOICES.clear()
            VOICES.update(speakers)
        logger.info(f"Voices: {VOICES}")
        self.model = MagpieTTSModel.from_pretrained(model_name).cuda().eval()
        self.sample_rate = int(getattr(self.model, "sample_rate", 22050))
        self._fade = np.linspace(0.0, 1.0, int(self.sample_rate * FADE_MS / 1000), dtype=np.float32)
        self.streamer = StreamingMagpie(self.model)
        t = time.perf_counter()
        for text in ("Warming up.", "This sentence makes the model allocate memory for longer replies, once."):
            self.synthesize(text, "aria", "en", True)
            self.streamer.stream(text, lambda _pcm: None, VOICES["aria"], measure_snr=False)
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

        resp = web.StreamResponse(
            headers={"Content-Type": "audio/L16", "X-Sample-Rate": str(self.tts.sample_rate)}
        )
        await resp.prepare(request)
        if body.get("stream", True):
            await self._speech_streamed(request, resp, normalize_for_speech(body.get("text", "")), voice, language, cfg)
        else:
            chunks = chunk_for_tts(body.get("text", ""), first_max=int(body.get("first_max", 48)))
            await self._speech_chunked(request, resp, chunks, voice, language, cfg)
        try:
            await resp.write_eof()
        except (ConnectionResetError, RuntimeError):
            pass
        return resp

    async def _speech_streamed(self, request, resp, text: str, voice: str, language: str, cfg: bool) -> None:
        if not text:
            return
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        cancel = threading.Event()

        def emit(pcm: np.ndarray) -> None:
            data = (np.clip(pcm, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
            loop.call_soon_threadsafe(queue.put_nowait, data)

        def run():
            try:
                return self.tts.streamer.stream(
                    text, emit, VOICES[voice], language=language, use_cfg=cfg, cancel=cancel, measure_snr=False
                )
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        async with self.lock:
            job = asyncio.ensure_future(asyncio.to_thread(run))
            while (data := await queue.get()) is not None:
                if request.transport is None or request.transport.is_closing():
                    cancel.set()
                    continue
                try:
                    await resp.write(data)
                except (ConnectionResetError, RuntimeError):
                    cancel.set()
            stats = await job
        logger.info(
            f"stream: first audio {stats.first_audio_ms or 0:.0f} ms, total {stats.total_ms:.0f} ms, "
            f"{stats.audio_s:.1f}s audio, {stats.windows} windows"
            + (" [cancelled]" if stats.cancelled else "")
            + (f" notes={stats.notes}" if stats.notes else "")
            + f": {text[:60]!r}"
        )

    async def _speech_chunked(self, request, resp, chunks: list[str], voice: str, language: str, cfg: bool) -> None:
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
        logger.info(f"chunked: {len(chunks)} chunk(s), first audio {first_ms or 0:.0f} ms, total {total:.0f} ms: {chunks[:1]}")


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
