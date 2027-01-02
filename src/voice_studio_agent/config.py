"""Configuration management for Voice Studio AI Agent."""

from __future__ import annotations

import json
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv as _load_dotenv
except ImportError:  # pragma: no cover - optional in minimal environments
    _load_dotenv = None


@dataclass
class AgentConfig:
    name: str = "Aria"
    company: str = "Voice Studio"
    role: str = "AI Voice Calling Receptionist"
    language: str = "en"
    greeting: str = (
        "Hello! Thank you for calling Voice Studio. "
        "This is Aria, how can I help you today?"
    )
    system_prompt: str = (
        "You are Aria, a friendly, concise AI voice calling agent. "
        "Keep responses to 1 to 3 short spoken sentences without markdown."
    )
    max_history_turns: int = 12
    temperature: float = 0.5
    max_tokens: int = 220


@dataclass
class LLMConfig:
    provider: str = "auto"  # auto | openrouter | openai | mock
    model: str = "openai/gpt-4o-mini"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    base_url: str = ""


@dataclass
class STTConfig:
    provider: str = "faster-whisper"  # faster-whisper | openai | mock
    model_size: str = "base"
    compute_type: str = "auto"


@dataclass
class TTSConfig:
    provider: str = "edge-tts"  # edge-tts | openai | mock
    voice: str = "en-US-AriaNeural"
    rate: str = "+0%"
    pitch: str = "+0Hz"


@dataclass
class StorageConfig:
    output_dir: str = "outputs"
    save_audio: bool = True
    save_transcripts: bool = True


@dataclass
class VoiceStudioConfig:
    agent: AgentConfig = field(default_factory=AgentConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)


def _merge_dataclass(cls: type[Any], data: dict[str, Any] | None) -> Any:
    if not data:
        return cls()
    valid_fields = {f_name for f_name in cls.__dataclass_fields__}
    filtered = {k: v for k, v in data.items() if k in valid_fields}
    return cls(**filtered)


def load_config(
    config_path: str | Path | None = None,
    *,
    load_env: bool = True,
) -> VoiceStudioConfig:
    """Load configuration from TOML/JSON and apply environment overrides."""
    if load_env and _load_dotenv is not None:
        _load_dotenv()

    raw: dict[str, Any] = {}
    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        if path.suffix == ".json":
            raw = json.loads(path.read_text(encoding="utf-8"))
        else:
            raw = tomllib.loads(path.read_text(encoding="utf-8"))
    else:
        default_toml = Path("configs/agent_config.toml")
        if default_toml.exists():
            raw = tomllib.loads(default_toml.read_text(encoding="utf-8"))

    cfg = VoiceStudioConfig(
        agent=_merge_dataclass(AgentConfig, raw.get("agent")),
        llm=_merge_dataclass(LLMConfig, raw.get("llm")),
        stt=_merge_dataclass(STTConfig, raw.get("stt")),
        tts=_merge_dataclass(TTSConfig, raw.get("tts")),
        storage=_merge_dataclass(StorageConfig, raw.get("storage")),
    )

    # Apply explicit environment variable overrides when set
    if env_model := os.getenv("LLM_MODEL"):
        cfg.llm.model = env_model
    if env_base_url := os.getenv("LLM_BASE_URL"):
        cfg.llm.base_url = env_base_url
    if env_stt := os.getenv("STT_PROVIDER"):
        cfg.stt.provider = env_stt
    if env_whisper := os.getenv("WHISPER_MODEL_SIZE"):
        cfg.stt.model_size = env_whisper
    if env_tts := os.getenv("TTS_PROVIDER"):
        cfg.tts.provider = env_tts
    if env_voice := os.getenv("TTS_VOICE"):
        cfg.tts.voice = env_voice

    return cfg
