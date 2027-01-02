# Notebooks

This directory contains Google Colab notebooks for prototyping, testing, and demonstrating the **Voice Studio AI Agent**.

## Available Notebooks

| Notebook | Purpose | Open in Colab |
| :--- | :--- | :--- |
| [`voice_studio_ai_agent_colab.ipynb`](voice_studio_ai_agent_colab.ipynb) | Full interactive STT → LLM → TTS voice calling studio with microphone capture, synthetic caller testing, Gradio web UI, and Google Drive export | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sushil-B2/Voice-Studio-Ai-agent/blob/main/notebooks/voice_studio_ai_agent_colab.ipynb) |

## Colab Setup Tips

1. **Runtime**: For fastest `faster-whisper` transcription, enable a GPU runtime via **Runtime → Change runtime type → T4 GPU**.
2. **API Keys**: Store `OPENROUTER_API_KEY` or `OPENAI_API_KEY` inside Colab **Secrets** (the key icon in the left sidebar) so keys are never hardcoded in notebook cells.
3. **Zero-Key Demo Mode**: If no API key is provided, the notebook automatically runs in offline `mock` mode for the LLM while still generating real neural TTS speech via `edge-tts` and local STT via `faster-whisper`.
4. **Persistence**: Enable the Google Drive mount cell to save call recordings and `transcript.json` / `transcript.md` logs across Colab restarts.
