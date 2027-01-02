"""Unit tests for configuration loading and environment overrides."""

from pathlib import Path

from voice_studio_agent.config import load_config


def test_load_default_toml_config() -> None:
    cfg = load_config(Path("configs/agent_config.toml"), load_env=False)
    assert cfg.agent.name == "Aria"
    assert cfg.agent.company == "Voice Studio"
    assert cfg.llm.provider == "auto"
    assert cfg.stt.provider == "faster-whisper"
    assert cfg.tts.provider == "edge-tts"


def test_env_overrides(monkeypatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "google/gemini-2.0-flash-001")
    monkeypatch.setenv("TTS_VOICE", "en-US-JennyNeural")
    monkeypatch.setenv("WHISPER_MODEL_SIZE", "small")

    cfg = load_config(Path("configs/agent_config.toml"), load_env=False)
    assert cfg.llm.model == "google/gemini-2.0-flash-001"
    assert cfg.tts.voice == "en-US-JennyNeural"
    assert cfg.stt.model_size == "small"
