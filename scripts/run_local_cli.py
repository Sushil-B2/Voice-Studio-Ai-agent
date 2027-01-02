"""Interactive local CLI simulator for testing the Voice Studio AI Agent."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly without `pip install -e .`
ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from voice_studio_agent.config import load_config  # noqa: E402
from voice_studio_agent.pipeline import VoiceCallPipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a local interactive call simulation with Voice Studio AI Agent."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT_DIR / "configs" / "agent_config.toml"),
        help="Path to TOML or JSON config file.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Force offline mock mode for LLM, STT, and TTS.",
    )
    parser.add_argument(
        "--audio",
        action="store_true",
        help="Synthesize TTS audio files for each agent reply.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.mock:
        cfg.llm.provider = "mock"
        cfg.stt.provider = "mock"
        cfg.tts.provider = "mock"

    pipeline = VoiceCallPipeline(cfg)
    greeting, _ = pipeline.start_session(synthesize_greeting=args.audio)
    print(f"\n[{cfg.agent.name}]: {greeting}\n")
    print("Type your message as the caller (type 'exit' or 'quit' to end call).\n")

    while True:
        try:
            user_input = input("[Caller]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nCall ended.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "bye"}:
            result = pipeline.process_text_turn(user_input, synthesize_audio=args.audio)
            print(f"[{cfg.agent.name}]: {result.assistant_text}")
            break

        result = pipeline.process_text_turn(user_input, synthesize_audio=args.audio)
        print(f"[{cfg.agent.name}]: {result.assistant_text}")
        if result.audio_output_path:
            print(f"  -> Audio saved: {result.audio_output_path} ({result.total_ms} ms)")

    json_path, md_path = pipeline.export_transcript()
    print(f"\nTranscript exported:\n  - {json_path}\n  - {md_path}\n")


if __name__ == "__main__":
    main()
