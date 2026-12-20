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


# Speech recognizer per session (lab F36)

def test_asr_defaults_to_nemotron():
    assert SessionOptions.from_request(None).asr == "nemotron"
    assert SessionOptions.from_request({"asr": "whisper"}).asr == "nemotron"
    assert SessionOptions.from_request({"asr": "voxtral"}).asr == "voxtral"


def test_llm_defaults_to_lightning():
    assert SessionOptions.from_request(None).llm == "lightning"
    assert SessionOptions.from_request({"llm": "gpt-9"}).llm == "lightning"
    assert SessionOptions.from_request({"llm": "super"}).llm == "super"


def test_alternative_llms_only_when_configured():
    from choana.voice.bot import llm_endpoint

    off = Config(llm_url="http://localhost:8000/v1", llm_model="lightning", llm_super_url="", llm_qwen_flash_url="", llm_gemma4_url="")
    assert list(off.llm_endpoints()) == ["lightning"]
    assert llm_endpoint(off, "super") == ("http://localhost:8000/v1", "lightning", "lightning")

    on = Config(llm_url="http://localhost:8000/v1", llm_model="lightning", llm_super_url="http://10.10.12.2:8000/v1",
                llm_qwen_flash_url="", llm_gemma4_url="http://localhost:8004/v1")
    assert list(on.llm_endpoints()) == ["lightning", "super", "gemma4"]
    assert llm_endpoint(on, "super") == ("http://10.10.12.2:8000/v1", "super", "super")
    assert llm_endpoint(on, "qwen-flash")[2] == "lightning"


def test_voxtral_only_when_configured():
    from choana.voice.bot import make_stt
    from choana.voice.nemotron_stt import NemotronSTTService
    from choana.voice.voxtral_stt import VoxtralSTTService

    off = Config(voxtral_url="")
    assert off.asr_backends() == ["nemotron"]
    stt, name = make_stt(off, "voxtral")
    assert name == "nemotron" and isinstance(stt, NemotronSTTService)

    on = Config(voxtral_url="ws://10.10.13.2:8002/v1/realtime")
    assert on.asr_backends() == ["nemotron", "voxtral"]
    assert on.voxtral_health_url == "http://10.10.13.2:8002/health"
    stt, name = make_stt(on, "voxtral")
    assert name == "voxtral" and isinstance(stt, VoxtralSTTService)


def test_voxtral_deltas_needed():
    from choana.voice.voxtral_stt import deltas_needed

    # speech ends 1.88 s into the session; deltas lead the audio by 0.16 s; 0.16 s margin
    assert deltas_needed(1.88, 0.16, 0.16) == 28
    assert deltas_needed(0.0, 0.48, 0.0) == 6
