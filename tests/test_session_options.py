"""Per-session options a client sends in its connect request (lab F34: model reasoning)."""

from choana.config import Config
from choana.voice.bot import SessionOptions, reasoning_settings


def test_reasoning_defaults_off():
    assert SessionOptions.from_request(None).reasoning is False
    assert SessionOptions.from_request({"voice": "leo"}).reasoning is False


def test_reasoning_only_for_true():
    assert SessionOptions.from_request({"reasoning": True}).reasoning is True
    assert SessionOptions.from_request({"reasoning": "yes"}).reasoning is False
    assert SessionOptions.from_request({"reasoning": 1}).reasoning is False


def test_reasoning_settings_raise_token_cap():
    cfg = Config(max_tokens=160, reasoning_tokens=1536)
    off, on = reasoning_settings(cfg, False), reasoning_settings(cfg, True)
    assert off["max_tokens"] == 160 and on["max_tokens"] == 1696
    assert off["extra"]["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
    assert on["extra"]["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True
