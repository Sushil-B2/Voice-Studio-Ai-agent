# Voice Studio AI Agent — Architecture & Development Guide

## 1. End-to-End Voice Pipeline

```
Caller Audio (.wav / Mic / Telephony Stream)
   │
   ▼
[1. Speech-to-Text (STT)]  ──► faster-whisper (Colab GPU/CPU) or OpenAI Whisper API
   │
   ▼
[2. Conversational Agent]  ──► VoiceCallAgent (Persona + Call Memory + OpenRouter / OpenAI / Mock)
   │
   ▼
[3. Text-to-Speech (TTS)]  ──► edge-tts (Zero-cost Neural Voices) or OpenAI TTS
   │
   ▼
Agent Audio Output (.mp3 / .wav) + Call Transcript (.json / .md)
```

## 2. Folder Breakdown

- `configs/agent_config.toml` — Central agent persona, greeting, LLM provider/model, STT, TTS, and storage settings.
- `notebooks/voice_studio_ai_agent_colab.ipynb` — Interactive Google Colab studio for GPU-accelerated STT, microphone recording, Gradio live testing, and Google Drive transcript persistence.
- `src/voice_studio_agent/config.py` — Typed dataclass loader combining `TOML`/`JSON` config with `.env` overrides.
- `src/voice_studio_agent/agent.py` — Stateful `VoiceCallAgent` with sliding history window, intent metadata tracking, OpenRouter/OpenAI client support, and deterministic mock fallback.
- `src/voice_studio_agent/tts_stt.py` — Pluggable `SpeechToText` and `TextToSpeech` adapters.
- `src/voice_studio_agent/pipeline.py` — `VoiceCallPipeline` measuring per-stage latency (`stt_ms`, `llm_ms`, `tts_ms`) and exporting call logs.
- `scripts/run_local_cli.py` — Fast terminal simulator for testing prompt flows without needing audio hardware.
- `tests/` — Automated unit tests using `pytest` in offline mock mode.

## 3. Future Production Telephony Roadmap

1. **Streaming WebSockets / WebRTC**: Connect `VoiceCallPipeline` to Twilio Media Streams, LiveKit, or Pipecat for sub-500ms turn latency.
2. **Voice Activity Detection (VAD) & Barge-In**: Interrupt TTS playback cleanly when the caller starts speaking mid-sentence.
3. **Tool Calling / CRM Integration**: Register booking, calendar, and knowledge-base lookup tools inside `VoiceCallAgent`.
4. **Evaluation Suite**: Replay recorded caller audio fixtures in CI and assert latency budgets and intent accuracy.
