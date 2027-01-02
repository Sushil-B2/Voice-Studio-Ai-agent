"""Pluggable Speech-to-Text (STT) and Text-to-Speech (TTS) adapters."""

from __future__ import annotations

import asyncio
import math
import os
import struct
import wave
from pathlib import Path
from typing import Any

from voice_studio_agent.config import STTConfig, TTSConfig


def _write_silent_wav(output_path: Path, duration_sec: float = 0.5) -> Path:
    """Create a valid minimal WAV file for offline/mock testing."""
    sample_rate = 16000
    num_samples = max(1, int(sample_rate * duration_sec))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        # Subtle low-amplitude sine tone so players recognize valid audio
        frames = bytearray()
        for i in range(num_samples):
            val = int(200 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return output_path


class SpeechToText:
    """Transcribes audio files using faster-whisper, OpenAI Whisper API, or mock."""

    def __init__(self, config: STTConfig | None = None) -> None:
        self.config = config or STTConfig()
        self._whisper_model: Any = None

    def _load_whisper(self) -> Any:
        if self._whisper_model is None:
            from faster_whisper import WhisperModel

            device = "cpu"
            compute_type = self.config.compute_type
            try:
                import torch

                if torch.cuda.is_available():
                    device = "cuda"
                    if compute_type == "auto":
                        compute_type = "float16"
            except ImportError:
                pass
            if compute_type == "auto":
                compute_type = "int8"

            self._whisper_model = WhisperModel(
                self.config.model_size,
                device=device,
                compute_type=compute_type,
            )
        return self._whisper_model

    def transcribe(self, audio_path: str | Path, language: str = "en") -> str:
        """Transcribe an audio file to text."""
        path = Path(audio_path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")

        provider = self.config.provider.lower().strip()
        if provider == "mock":
            return f"[mock transcription of {path.name}]"

        if provider == "openai":
            from openai import OpenAI

            client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            with path.open("rb") as audio_file:
                result = client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file,
                    language=language,
                )
            return result.text.strip()

        model = self._load_whisper()
        segments, _ = model.transcribe(str(path), language=language, vad_filter=True)
        return " ".join(seg.text.strip() for seg in segments).strip()


class TextToSpeech:
    """Synthesizes speech using edge-tts, OpenAI TTS, or mock WAV output."""

    def __init__(self, config: TTSConfig | None = None) -> None:
        self.config = config or TTSConfig()

    async def _synthesize_edge_async(self, text: str, output_path: Path) -> Path:
        import edge_tts

        output_path.parent.mkdir(parents=True, exist_ok=True)
        communicate = edge_tts.Communicate(
            text=text,
            voice=self.config.voice,
            rate=self.config.rate,
            pitch=self.config.pitch,
        )
        await communicate.save(str(output_path))
        return output_path

    def synthesize(self, text: str, output_path: str | Path) -> Path:
        """Synthesize spoken audio for `text` and return the saved file path."""
        path = Path(output_path)
        provider = self.config.provider.lower().strip()

        if provider == "mock":
            wav_path = path.with_suffix(".wav")
            return _write_silent_wav(wav_path)

        if provider == "openai":
            from openai import OpenAI

            path.parent.mkdir(parents=True, exist_ok=True)
            client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            response = client.audio.speech.create(
                model="gpt-4o-mini-tts",
                voice="alloy",
                input=text,
            )
            response.stream_to_file(str(path))
            return path

        # Default: edge-tts (works in both standard Python and Colab event loops)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import nest_asyncio

            nest_asyncio.apply()
            return loop.run_until_complete(self._synthesize_edge_async(text, path))
        return asyncio.run(self._synthesize_edge_async(text, path))
