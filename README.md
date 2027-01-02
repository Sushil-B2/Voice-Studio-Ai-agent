# Voice Studio AI Agent

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sushil-B2/Voice-Studio-Ai-agent/blob/main/notebooks/voice_studio_ai_agent_colab.ipynb)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Modular **AI Voice Calling Agent** development project featuring an end-to-end **Speech-to-Text (STT) → Conversational LLM Agent → Text-to-Speech (TTS)** pipeline, local CLI simulator, and a ready-to-run **Google Colab Studio** notebook for prototyping and future experimentation.

---

## Project Structure

```text
Voice-Studio-Ai-agent/
├── configs/
│   └── agent_config.toml                 # Default agent persona, LLM, STT, TTS, and storage settings
├── docs/
│   └── architecture.md                   # Pipeline architecture and telephony roadmap
├── notebooks/
│   ├── README.md                         # Colab usage guide and persistence tips
│   └── voice_studio_ai_agent_colab.ipynb # Interactive Google Colab Voice Studio notebook
├── scripts/
│   └── run_local_cli.py                  # Interactive local terminal call simulator
├── src/
│   └── voice_studio_agent/
│       ├── __init__.py                   # Public package exports
│       ├── agent.py                      # Stateful VoiceCallAgent (OpenRouter / OpenAI / Mock)
│       ├── config.py                     # TOML/JSON + .env configuration loader
│       ├── pipeline.py                   # STT -> LLM -> TTS orchestrator & transcript exporter
│       └── tts_stt.py                    # Pluggable faster-whisper, edge-tts, OpenAI & mock adapters
├── tests/
│   ├── test_agent.py                     # End-to-end pipeline & transcript tests (offline mock mode)
│   └── test_config.py                    # Configuration & environment override tests
├── .env.example                          # API key & provider environment template
├── .gitignore                            # Ignore secrets, caches, audio outputs, and venvs
├── LICENSE                               # Apache 2.0 License
├── pyproject.toml                        # Build metadata, pytest, and ruff settings
├── requirements.txt                      # Core Python dependencies
└── requirements-colab.txt                # Colab extras (Gradio UI, pydub, nest-asyncio)
```

---

## Quick Start

### Option 1: Run in Google Colab (Recommended for Voice & GPU Prototyping)

Click the **Open In Colab** badge above or open [`notebooks/voice_studio_ai_agent_colab.ipynb`](notebooks/voice_studio_ai_agent_colab.ipynb).

Inside Colab you can:
- Verify GPU availability (`T4` recommended for `faster-whisper`).
- Clone/sync this repository and install dependencies in one cell.
- Optionally mount **Google Drive** to persist call audio and transcripts across sessions.
- Configure `OPENROUTER_API_KEY` or `OPENAI_API_KEY` via **Colab Secrets** (or run in zero-key `mock` mode).
- Test with synthetic caller audio, live browser microphone capture, or a shareable **Gradio Voice Studio UI**.
- Export structured `transcript.json` and `transcript.md` call logs with per-stage latency metrics.

### Option 2: Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/Sushil-B2/Voice-Studio-Ai-agent.git
cd Voice-Studio-Ai-agent

# 2. Create a virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Configure environment variables (optional; runs in mock mode without keys)
cp .env.example .env

# 4. Run the interactive CLI call simulator
python scripts/run_local_cli.py --mock
```

Remove `--mock` once you set `OPENROUTER_API_KEY` or `OPENAI_API_KEY` in `.env`.

---

## Configuration

Edit [`configs/agent_config.toml`](configs/agent_config.toml) or override via `.env`:

| Setting | Default | Description |
| :--- | :--- | :--- |
| `agent.name` | `Aria` | Spoken agent persona name |
| `llm.provider` | `auto` | `auto` (uses OpenRouter/OpenAI if key present, else `mock`), `openrouter`, `openai`, `mock` |
| `llm.model` | `openai/gpt-4o-mini` | Chat model identifier |
| `stt.provider` | `faster-whisper` | `faster-whisper`, `openai`, or `mock` |
| `stt.model_size` | `base` | Whisper checkpoint (`tiny`, `base`, `small`, `medium`) |
| `tts.provider` | `edge-tts` | `edge-tts`, `openai`, or `mock` |
| `tts.voice` | `en-US-AriaNeural` | Neural voice ID |

---

## Running Tests & Linting

```bash
pytest -v
ruff check src tests scripts
```

---

## Future Roadmap

See [`docs/architecture.md`](docs/architecture.md) for the planned progression toward:
- Real-time telephony & WebRTC streaming (Twilio Media Streams / LiveKit / Pipecat)
- Voice Activity Detection (VAD) and caller barge-in interruption handling
- Tool calling for calendar booking, CRM updates, and knowledge-base retrieval
- Automated audio fixture evaluation and latency regression checks

---

## License

Licensed under the [Apache License 2.0](LICENSE).
