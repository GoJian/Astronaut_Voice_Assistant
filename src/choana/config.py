"""Runtime configuration, from environment variables (and an optional .env file).

  CHOANA_LLM_URL        default http://localhost:8000/v1
  CHOANA_LLM_MODEL      default lightning
  CHOANA_ASR_URL        default ws://localhost:8080
  CHOANA_VOXTRAL_URL    vLLM realtime endpoint of Voxtral Realtime, offered as a second speech
                        recognizer per session (default empty: Nemotron only; lab F36)
  CHOANA_LLM_SUPER_URL, CHOANA_LLM_QWEN_FLASH_URL, CHOANA_LLM_GEMMA4_URL
                        alternative language models offered per session, each an OpenAI-
                        compatible endpoint serving the model under its key (default empty; lab F37)
  CHOANA_TTS_URL        default http://localhost:8001
  CHOANA_TTS            magpie (default) | kokoro (CPU fallback; needs pipecat-ai[kokoro])
  CHOANA_VOICE          default Magpie voice: aria, sofia, leo, jason, john
  CHOANA_TTS_CFG        1 (default) | 0: Magpie classifier-free guidance
  CHOANA_MAX_TOKENS     cap on reply length in tokens (default 160)
  CHOANA_REASONING_TOKENS extra token allowance when a session turns model reasoning on (default 1536)
  CHOANA_HEALTH         connect the crew-health mission core (default 1; 0 = Milestone 0 behaviour)
  CHOANA_HEALTH_SCENARIO simulated scenario at start (default nominal)
  CHOANA_HEALTH_DB      SQLite file for health data (default: memory, lost on restart)
  CHOANA_TURN_STOP_SECS silence after which a turn ends even if Smart Turn judges it
                        incomplete (default 1.5; Pipecat's default is 3)
  CHOANA_RUN_LABEL      free-text label written with each latency record
  CHOANA_LOG_DIR        default ./logs

Two-node layout (LLM on jspark1, speech on jspark2 over the direct link):
  CHOANA_ASR_URL=ws://10.10.12.2:8080  CHOANA_TTS_URL=http://10.10.12.2:8001
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv(override=False)

VOICES = ["aria", "sofia", "leo", "jason", "john"]

# Measured, not assumed from the names: median F0 (pYIN) of two test sentences per voice,
# 2026-11-20 (lab notebook F15). Leo's name reads as male, but its pitch sits with Aria's
# and Sofia's. Clients show this so a voice's name does not mislead.
VOICE_INFO = {
    "aria": {"pitch": "higher", "f0_hz": 179},
    "sofia": {"pitch": "higher", "f0_hz": 196},
    "leo": {"pitch": "higher", "f0_hz": 198},
    "jason": {"pitch": "lower", "f0_hz": 113},
    "john": {"pitch": "lower", "f0_hz": 114},
}


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Config:
    llm_url: str = field(default_factory=lambda: _env("CHOANA_LLM_URL", "http://localhost:8000/v1"))
    llm_model: str = field(default_factory=lambda: _env("CHOANA_LLM_MODEL", "lightning"))
    asr_url: str = field(default_factory=lambda: _env("CHOANA_ASR_URL", "ws://localhost:8080"))
    voxtral_url: str = field(default_factory=lambda: _env("CHOANA_VOXTRAL_URL", ""))
    # Alternative language models, chosen per session (lab F37). Each URL is an OpenAI-compatible
    # vLLM endpoint whose served model name is the key (super, qwen-flash, gemma4).
    llm_super_url: str = field(default_factory=lambda: _env("CHOANA_LLM_SUPER_URL", ""))
    llm_qwen_flash_url: str = field(default_factory=lambda: _env("CHOANA_LLM_QWEN_FLASH_URL", ""))
    llm_gemma4_url: str = field(default_factory=lambda: _env("CHOANA_LLM_GEMMA4_URL", ""))
    tts_url: str = field(default_factory=lambda: _env("CHOANA_TTS_URL", "http://localhost:8001"))
    tts_engine: str = field(default_factory=lambda: _env("CHOANA_TTS", "magpie"))
    voice: str = field(default_factory=lambda: _env("CHOANA_VOICE", "aria"))
    tts_cfg: bool = field(default_factory=lambda: _env("CHOANA_TTS_CFG", "1") == "1")
    max_tokens: int = field(default_factory=lambda: int(_env("CHOANA_MAX_TOKENS", "160")))
    reasoning_tokens: int = field(default_factory=lambda: int(_env("CHOANA_REASONING_TOKENS", "1536")))
    health: bool = field(default_factory=lambda: _env("CHOANA_HEALTH", "1") not in ("0", "false", "no"))
    health_scenario: str = field(default_factory=lambda: _env("CHOANA_HEALTH_SCENARIO", "nominal"))
    health_db: str = field(default_factory=lambda: _env("CHOANA_HEALTH_DB", ":memory:"))
    turn_stop_secs: float = field(default_factory=lambda: float(_env("CHOANA_TURN_STOP_SECS", "1.5")))
    run_label: str = field(default_factory=lambda: _env("CHOANA_RUN_LABEL", ""))
    log_dir: str = field(default_factory=lambda: _env("CHOANA_LOG_DIR", "logs"))

    @property
    def asr_health_url(self) -> str:
        return self.asr_url.replace("ws://", "http://").replace("wss://", "https://").rstrip("/") + "/health"

    @property
    def voxtral_health_url(self) -> str:
        base = self.voxtral_url.replace("ws://", "http://").replace("wss://", "https://")
        return base.removesuffix("/").removesuffix("/v1/realtime") + "/health"

    def llm_endpoints(self) -> dict[str, tuple[str, str]]:
        """Language models offered for a session: key -> (base URL, served model name). The
        default (CHOANA_LLM_URL, CHOANA_LLM_MODEL) is always first, under the key "lightning"."""
        endpoints = {"lightning": (self.llm_url, self.llm_model)}
        for key, url in (("super", self.llm_super_url), ("qwen-flash", self.llm_qwen_flash_url), ("gemma4", self.llm_gemma4_url)):
            if url:
                endpoints[key] = (url, key)
        return endpoints

    def asr_backends(self) -> list[str]:
        """Speech recognizers a session may choose; the first is the default."""
        return ["nemotron"] + (["voxtral"] if self.voxtral_url else [])
