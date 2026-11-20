"""Frame-level streaming for Magpie TTS (NeMo 3.0).

Magpie generates codec frames autoregressively (2 frames, ~93 ms of audio, per
step on a DGX Spark in ~27 ms), but `do_tts` decodes audio only after the whole
utterance is generated. This module streams instead:

* It watches generation through `embed_audio_tokens`, which the generation loop
  calls once per step with every audio code generated so far. Wrapping that one
  method gives a per-step view without copying NeMo's generation loop, which
  keeps the hook small and easy to re-check on NeMo upgrades.
* New frames are decoded in windows with `left_ctx` frames of left context and
  `lookahead` frames of right context, and joined with a short crossfade, so
  chunk boundaries are inaudible.
* When a text chunk finishes, the exact (EOS-trimmed) codes NeMo returns replace
  the provisional ones, and the remainder is decoded from those.
* Setting `cancel` aborts generation at the next step (barge-in).

`last_stats` reports time to first audio and the SNR of the streamed audio
against a single full decode of the same final codes, so boundary artifacts are
measured rather than assumed.
"""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch


class _Cancelled(Exception):
    pass


@dataclass
class StreamConfig:
    first_frames: int = 4  # frames in the first emitted chunk (~186 ms of audio)
    chunk_frames: int = 8  # frames per later chunk (~370 ms); decode costs ~21 ms per call
    # Measured 2026-11-19 (lab notebook): the codec decoder needs ~24 frames (~1.1 s)
    # of left context to match a full decode. SNR vs full decode: L=6 11 dB,
    # L=12 21 dB, L=24 74-92 dB. Decode time is ~21 ms per call regardless.
    left_ctx: int = 24  # frames of decoder left context per window
    lookahead: int = 3  # frames of right context (also holds back frames EOS trimming may drop)
    crossfade: int = 0  # samples blended at window boundaries; unnecessary with L=24
    edge_fade: int = 176  # samples (~8 ms) faded in/out at utterance start/end


@dataclass
class StreamStats:
    first_audio_ms: float | None = None
    total_ms: float = 0.0
    audio_s: float = 0.0
    windows: int = 0
    snr_db: float | None = None
    cancelled: bool = False
    text_chunks: int = 0
    notes: list[str] = field(default_factory=list)


class StreamingMagpie:
    def __init__(self, model, config: StreamConfig | None = None):
        self.m = model
        self.cfg = config or StreamConfig()
        self.spf = int(model.codec_model_samples_per_frame)
        self.stack = int(model.frame_stacking_factor)
        self.sample_rate = int(model.sample_rate)
        self.last_stats = StreamStats()

    # ---- codec helpers -----------------------------------------------------------
    def _decode(self, codes: torch.Tensor) -> np.ndarray:
        n = codes.shape[-1]
        audio, lens, _ = self.m._codec_helper.codes_to_audio(codes, torch.tensor([n], device=codes.device))
        return audio[0, : int(lens[0])].float().cpu().numpy()

    # ---- main entry ----------------------------------------------------------------
    @torch.inference_mode()
    def stream(
        self,
        text: str,
        emit: Callable[[np.ndarray], None],
        speaker_index: int,
        language: str = "en",
        use_cfg: bool = True,
        cancel: threading.Event | None = None,
        measure_snr: bool = True,
    ) -> StreamStats:
        from nemo.collections.tts.models import magpietts as mt

        m, c = self.m, self.cfg
        stats = StreamStats()
        t0 = time.perf_counter()
        cancel = cancel or threading.Event()

        if language == "ja":
            text = re.sub(r"\s+", "", text)
        tok_name = mt.get_tokenizer_for_language(language, list(m.tokenizer.tokenizers.keys()))
        chunks, chunk_lens, _ = mt.chunk_text_for_inference(
            text=text, language=language, tokenizer_name=tok_name, text_tokenizer=m.tokenizer, eos_token_id=m.eos_id
        )
        stats.text_chunks = len(chunks)

        committed: list[torch.Tensor] = []  # exact codes of finished text chunks, (1, C, T)
        state = {"emitted": 0, "tail": None, "first": True}

        def total_codes(current: torch.Tensor | None) -> torch.Tensor | None:
            parts = committed + ([current] if current is not None and current.shape[-1] else [])
            return torch.cat(parts, dim=-1) if parts else None

        def emit_audio(pcm: np.ndarray, final: bool) -> None:
            if state["first"]:
                f = min(c.edge_fade, len(pcm))
                pcm[:f] *= np.linspace(0.0, 1.0, f, dtype=np.float32)
                state["first"] = False
                stats.first_audio_ms = (time.perf_counter() - t0) * 1000
            if final:
                f = min(c.edge_fade, len(pcm))
                if f:
                    pcm[-f:] *= np.linspace(1.0, 0.0, f, dtype=np.float32)
            stats.windows += 1
            emit(pcm)

        def flush(codes: torch.Tensor, upto: int, final: bool) -> None:
            """Emit audio for frames [emitted, upto) decoded with context from `codes`."""
            start_f = state["emitted"]
            if upto <= start_f:
                return
            win_lo = max(0, start_f - c.left_ctx)
            win_hi = codes.shape[-1] if final else min(codes.shape[-1], upto + c.lookahead)
            audio = self._decode(codes[:, :, win_lo:win_hi])
            a = (start_f - win_lo) * self.spf
            b = len(audio) if final else min(len(audio), (upto - win_lo) * self.spf)
            seg = audio[a:b].copy()
            tail = state["tail"]
            if tail is not None and len(seg):
                n = min(len(tail), len(seg))
                w = np.linspace(0.0, 1.0, n, dtype=np.float32)
                seg[:n] = tail[:n] * (1.0 - w) + seg[:n] * w
            state["tail"] = None if final else audio[b : b + c.crossfade].copy()
            state["emitted"] = upto
            emit_audio(seg, final)

        orig_embed = m.embed_audio_tokens

        def hook(audio_tokens, audio_tokens_lens):
            if cancel.is_set():
                raise _Cancelled()
            current = audio_tokens[:, :, self.stack :]  # drop the BOS frames
            codes = total_codes(current)
            if codes is not None:
                ready = codes.shape[-1] - c.lookahead
                need = c.first_frames if state["emitted"] == 0 else c.chunk_frames
                if ready - state["emitted"] >= need:
                    flush(codes, ready, final=False)
            return orig_embed(audio_tokens, audio_tokens_lens)

        m.embed_audio_tokens = hook
        try:
            chunk_state = m.create_chunk_state(batch_size=1)
            for i, (tokens, tokens_len) in enumerate(zip(chunks, chunk_lens)):
                batch = {
                    "text": tokens.unsqueeze(0).to(m.device),
                    "text_lens": torch.tensor([tokens_len], device=m.device, dtype=torch.long),
                    "speaker_indices": speaker_index,
                }
                out = m.generate_speech(
                    batch,
                    chunk_state=chunk_state,
                    end_of_text=[i == len(chunks) - 1],
                    beginning_of_text=i == 0,
                    use_cfg=use_cfg,
                    use_local_transformer_for_inference=True,
                )
                n = int(out.predicted_codes_lens[0])
                if n > 0:
                    committed.append(out.predicted_codes[:, :, :n])
                codes = total_codes(None)
                if codes is not None and state["emitted"] > codes.shape[-1]:
                    stats.notes.append(f"streamed {state['emitted'] - codes.shape[-1]} frame(s) past EOS trim")
            codes = total_codes(None)
            if codes is not None:
                flush(codes, codes.shape[-1], final=True)
                stats.audio_s = codes.shape[-1] * self.spf / self.sample_rate
                if measure_snr:
                    stats.snr_db = self._snr_against_full(codes)
        except _Cancelled:
            stats.cancelled = True
        finally:
            m.embed_audio_tokens = orig_embed
            stats.total_ms = (time.perf_counter() - t0) * 1000
            self.last_stats = stats
        return stats

    # ---- quality check ------------------------------------------------------------
    def _snr_against_full(self, codes: torch.Tensor) -> float | None:
        """Not run on the audio path: called after the last chunk was emitted."""
        if getattr(self, "_collect", None) is None:
            return None
        streamed = np.concatenate(self._collect) if self._collect else np.zeros(0, np.float32)
        full = self._decode(codes)
        n = min(len(streamed), len(full))
        if n == 0:
            return None
        # Ignore the faded edges, which differ by design.
        e = self.cfg.edge_fade
        s, f = streamed[e : n - e], full[e : n - e]
        noise = np.sum((s - f) ** 2)
        return float(10 * np.log10(np.sum(f**2) / noise)) if noise > 0 else float("inf")

    def stream_collect(self, text: str, speaker_index: int, **kw) -> tuple[np.ndarray, StreamStats]:
        """Test helper: stream into a list and measure SNR against a full decode."""
        self._collect = []
        try:
            stats = self.stream(text, self._collect.append, speaker_index, **kw)
            audio = np.concatenate(self._collect) if self._collect else np.zeros(0, np.float32)
        finally:
            self._collect = None
        return audio, stats
