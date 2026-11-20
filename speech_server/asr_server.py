"""Streaming ASR WebSocket server for Nemotron Speech (cache-aware FastConformer-RNNT).

Adapted from pipecat-ai/nemotron-january-2026 (MIT License, Copyright (c) Daily);
see NOTICE. Changes: explicit segment protocol, client-side speech gating, timing
fields for latency measurement, and simplified state handling.

Protocol (one WebSocket per audio stream, path "/"):
  client -> server  binary   int16 little-endian mono PCM at 16 kHz
  client -> server  text     {"type": "finalize"}  close the current segment
  client -> server  text     {"type": "reset"}     drop the current segment silently
  server -> client  text     {"type": "ready"}
  server -> client  text     {"type": "interim", "text": str}
  server -> client  text     {"type": "final", "text": str, "audio_ms": int, "finalize_ms": float}

The client is expected to stream audio only while the user is speaking (plus a
short pre-roll), so a segment is bounded by one utterance.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from aiohttp import WSMsgType, web
from loguru import logger

SAMPLE_RATE = 16000
DEFAULT_MODEL = "nvidia/nemotron-speech-streaming-en-0.6b"
# att_context_size right context -> algorithmic latency of each chunk.
RIGHT_CONTEXT_MS = {0: 80, 1: 160, 6: 560, 13: 1120}


@dataclass
class Segment:
    audio: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    emitted_frames: int = 0
    cache: tuple[Any, Any, Any] | None = None
    hyps: Any = None
    pred_out: Any = None
    text: str = ""


class StreamingASR:
    """Owns the model; all methods run on a worker thread under one lock."""

    def __init__(self, model_name: str, right_context: int):
        import nemo.collections.asr as nemo_asr
        from omegaconf import OmegaConf

        logger.info(f"Loading {model_name} (right context {RIGHT_CONTEXT_MS[right_context]} ms)")
        self.model = nemo_asr.models.ASRModel.from_pretrained(model_name, map_location="cpu")
        self.model = self.model.cuda().eval()
        self.model.encoder.set_default_att_context_size([70, right_context])
        # Plain greedy decoding; the CUDA-graph decoder is not reliable on GB10 yet.
        self.model.change_decoding_strategy(
            decoding_cfg=OmegaConf.create(
                {
                    "strategy": "greedy",
                    "greedy": {"max_symbols": 10, "loop_labels": False, "use_cuda_graph_decoder": False},
                }
            )
        )
        self.model.preprocessor.featurizer.dither = 0.0

        scfg = self.model.encoder.streaming_cfg
        hop_sec = self.model.cfg.preprocessor.get("window_stride", 0.01)
        self.hop = int(hop_sec * SAMPLE_RATE)
        self.shift = scfg.shift_size[1] if isinstance(scfg.shift_size, list) else scfg.shift_size
        pre = scfg.pre_encode_cache_size
        self.pre_cache = pre[1] if isinstance(pre, list) else pre
        self.drop_extra = scfg.drop_extra_pre_encoded
        # Trailing silence so the last word clears the encoder look-ahead and decoder.
        self.final_pad = (right_context + 1) * self.shift * self.hop
        logger.info(f"chunk={self.shift * hop_sec * 1000:.0f} ms pre_cache={self.pre_cache} frames")
        self._warmup()

    def new_segment(self) -> Segment:
        seg = Segment()
        seg.cache = tuple(self.model.encoder.get_initial_cache_state(batch_size=1))
        return seg

    def _warmup(self) -> None:
        t = time.perf_counter()
        seg = self.new_segment()
        seg.audio = np.zeros(SAMPLE_RATE, dtype=np.float32)
        while self.step(seg) is not None and seg.emitted_frames * self.hop < SAMPLE_RATE // 2:
            pass
        self.finalize(seg)
        logger.info(f"Warmup done in {(time.perf_counter() - t) * 1000:.0f} ms")

    def ready_for_step(self, seg: Segment) -> bool:
        return len(seg.audio) >= (seg.emitted_frames + self.shift + 1) * self.hop

    def _run(self, seg: Segment, mel: torch.Tensor, start: int, end: int | None, keep_all: bool) -> str:
        drop = 0 if seg.emitted_frames == 0 else self.drop_extra
        chunk = mel[:, :, start:end]
        length = torch.tensor([chunk.shape[-1]], device="cuda")
        (seg.pred_out, texts, c0, c1, c2, seg.hyps) = self.model.conformer_stream_step(
            processed_signal=chunk,
            processed_signal_length=length,
            cache_last_channel=seg.cache[0],
            cache_last_time=seg.cache[1],
            cache_last_channel_len=seg.cache[2],
            keep_all_outputs=keep_all,
            previous_hypotheses=seg.hyps,
            previous_pred_out=seg.pred_out,
            drop_extra_pre_encoded=drop,
            return_transcription=True,
        )
        seg.cache = (c0, c1, c2)
        if texts and texts[0]:
            hyp = texts[0]
            seg.text = hyp.text if hasattr(hyp, "text") else str(hyp)
        return seg.text

    def _mel(self, audio: np.ndarray) -> torch.Tensor:
        sig = torch.from_numpy(audio).unsqueeze(0).cuda()
        mel, _ = self.model.preprocessor(input_signal=sig, length=torch.tensor([len(audio)], device="cuda"))
        return mel

    @torch.inference_mode()
    def step(self, seg: Segment) -> str | None:
        """Run one streaming chunk if enough audio is buffered; returns the running text."""
        if not self.ready_for_step(seg):
            return None
        mel = self._mel(seg.audio)
        # The last mel frame depends on audio not yet received, so leave it for later.
        if mel.shape[-1] - 1 - seg.emitted_frames < self.shift:
            return None
        start = 0 if seg.emitted_frames == 0 else seg.emitted_frames - self.pre_cache
        end = seg.emitted_frames + self.shift
        text = self._run(seg, mel, start, end, keep_all=False)
        seg.emitted_frames += self.shift
        return text

    @torch.inference_mode()
    def finalize(self, seg: Segment) -> str:
        """Flush the segment with trailing silence and return its full transcript."""
        if len(seg.audio) == 0:
            return seg.text
        seg.audio = np.concatenate([seg.audio, np.zeros(self.final_pad, dtype=np.float32)])
        mel = self._mel(seg.audio)
        if mel.shape[-1] - seg.emitted_frames <= 0:
            return seg.text
        start = 0 if seg.emitted_frames == 0 else seg.emitted_frames - self.pre_cache
        return self._run(seg, mel, start, None, keep_all=True)


class ASRServer:
    def __init__(self, asr: StreamingASR):
        self.asr = asr
        self.lock = asyncio.Lock()  # one model, many connections: serialize GPU calls

    async def _call(self, fn, *args):
        async with self.lock:
            return await asyncio.to_thread(fn, *args)

    async def health(self, _request: web.Request) -> web.Response:
        return web.json_response({"status": "ok"})

    async def handle(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(max_msg_size=8 * 1024 * 1024, heartbeat=20)
        await ws.prepare(request)
        sid = uuid.uuid4().hex[:8]
        seg = await self._call(self.asr.new_segment)
        logger.info(f"[{sid}] connected")
        await ws.send_str(json.dumps({"type": "ready"}))
        try:
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    pcm = np.frombuffer(msg.data, dtype=np.int16).astype(np.float32) / 32768.0
                    seg.audio = np.concatenate([seg.audio, pcm])
                    while self.asr.ready_for_step(seg):
                        before = seg.text
                        text = await self._call(self.asr.step, seg)
                        if text is None:
                            break
                        if text != before:
                            await ws.send_str(json.dumps({"type": "interim", "text": text}))
                elif msg.type == WSMsgType.TEXT:
                    kind = json.loads(msg.data).get("type")
                    if kind == "finalize":
                        audio_ms = int(len(seg.audio) * 1000 / SAMPLE_RATE)
                        t = time.perf_counter()
                        text = await self._call(self.asr.finalize, seg)
                        ms = (time.perf_counter() - t) * 1000
                        await ws.send_str(
                            json.dumps({"type": "final", "text": text.strip(), "audio_ms": audio_ms, "finalize_ms": round(ms, 1)})
                        )
                        logger.info(f"[{sid}] final ({audio_ms} ms audio, {ms:.0f} ms): {text!r}")
                        seg = await self._call(self.asr.new_segment)
                    elif kind == "reset":
                        seg = await self._call(self.asr.new_segment)
                    else:
                        logger.warning(f"[{sid}] unknown message {kind!r}")
                elif msg.type == WSMsgType.ERROR:
                    logger.error(f"[{sid}] websocket error {ws.exception()}")
        finally:
            logger.info(f"[{sid}] disconnected")
        return ws


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--right-context", type=int, default=1, choices=sorted(RIGHT_CONTEXT_MS))
    a = p.parse_args()
    server = ASRServer(StreamingASR(a.model, a.right_context))
    app = web.Application()
    app.router.add_get("/health", server.health)
    app.router.add_get("/", server.handle)
    web.run_app(app, host=a.host, port=a.port, print=lambda *_: logger.info(f"ASR listening on :{a.port}"))


if __name__ == "__main__":
    main()
