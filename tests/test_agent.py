"""Unit tests for VoiceCallAgent and VoiceCallPipeline in offline mock mode."""

import json
from pathlib import Path

from voice_studio_agent.config import load_config
from voice_studio_agent.pipeline import VoiceCallPipeline
from voice_studio_agent.tts_stt import _write_silent_wav


def test_mock_conversation_and_transcript_export(tmp_path: Path) -> None:
    cfg = load_config(Path("configs/agent_config.toml"), load_env=False)
    cfg.llm.provider = "mock"
    cfg.stt.provider = "mock"
    cfg.tts.provider = "mock"
    cfg.storage.output_dir = str(tmp_path)

    pipeline = VoiceCallPipeline(cfg)
    greeting, greeting_audio = pipeline.start_session(synthesize_greeting=True)

    assert "Aria" in greeting
    assert greeting_audio is not None and greeting_audio.exists()

    turn1 = pipeline.process_text_turn("I want to book a demo call tomorrow")
    assert "schedule" in turn1.assistant_text.lower()
    assert pipeline.agent.call_metadata["caller_intent"] == "booking"
    assert turn1.audio_output_path is not None
    assert Path(turn1.audio_output_path).exists()

    sample_wav = _write_silent_wav(tmp_path / "caller_input.wav")
    turn2 = pipeline.process_audio_turn(sample_wav)
    assert "[mock transcription of caller_input.wav]" in turn2.user_text
    assert turn2.turn_index == 2

    json_path, md_path = pipeline.export_transcript()
    assert json_path.exists()
    assert md_path.exists()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(payload["metrics"]) == 2
    assert payload["metadata"]["turns"] == 2
