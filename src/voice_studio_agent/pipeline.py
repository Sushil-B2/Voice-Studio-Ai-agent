"""End-to-end voice turn orchestration and call transcript persistence."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from voice_studio_agent.agent import VoiceCallAgent
from voice_studio_agent.config import VoiceStudioConfig, load_config
from voice_studio_agent.tts_stt import SpeechToText, TextToSpeech


@dataclass
class TurnResult:
    turn_index: int
    user_text: str
    assistant_text: str
    audio_output_path: str | None
    stt_ms: float
    llm_ms: float
    tts_ms: float
    total_ms: float


class VoiceCallPipeline:
    """Coordinates STT -> VoiceCallAgent -> TTS and exports call logs."""

    def __init__(self, config: VoiceStudioConfig | None = None) -> None:
        self.config = config or load_config()
        self.agent = VoiceCallAgent(self.config.agent, self.config.llm)
        self.stt = SpeechToText(self.config.stt)
        self.tts = TextToSpeech(self.config.tts)
        self.turn_results: list[TurnResult] = []
        self.session_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    @property
    def output_dir(self) -> Path:
        return Path(self.config.storage.output_dir) / f"call_{self.session_id}"

    def start_session(self, synthesize_greeting: bool = False) -> tuple[str, Path | None]:
        """Start a new call session and optionally synthesize the greeting audio."""
        greeting = self.agent.start_call()
        self.turn_results = []
        audio_path: Path | None = None
        if synthesize_greeting:
            audio_file = self.output_dir / "turn_00_greeting.mp3"
            audio_path = self.tts.synthesize(greeting, audio_file)
        return greeting, audio_path

    def process_text_turn(
        self, user_text: str, *, synthesize_audio: bool = True
    ) -> TurnResult:
        """Run LLM response and optional TTS synthesis for a text turn."""
        t_start = time.perf_counter()

        t_llm_start = time.perf_counter()
        assistant_text = self.agent.respond(user_text)
        llm_ms = (time.perf_counter() - t_llm_start) * 1000.0

        turn_idx = len(self.turn_results) + 1
        audio_path_str: str | None = None
        tts_ms = 0.0
        if synthesize_audio:
            t_tts_start = time.perf_counter()
            out_file = self.output_dir / f"turn_{turn_idx:02d}_agent.mp3"
            saved_path = self.tts.synthesize(assistant_text, out_file)
            audio_path_str = str(saved_path)
            tts_ms = (time.perf_counter() - t_tts_start) * 1000.0

        total_ms = (time.perf_counter() - t_start) * 1000.0
        result = TurnResult(
            turn_index=turn_idx,
            user_text=user_text,
            assistant_text=assistant_text,
            audio_output_path=audio_path_str,
            stt_ms=0.0,
            llm_ms=round(llm_ms, 2),
            tts_ms=round(tts_ms, 2),
            total_ms=round(total_ms, 2),
        )
        self.turn_results.append(result)
        return result

    def process_audio_turn(self, audio_path: str | Path) -> TurnResult:
        """Run full STT -> LLM -> TTS pipeline for a caller audio recording."""
        t_start = time.perf_counter()

        t_stt_start = time.perf_counter()
        user_text = self.stt.transcribe(
            audio_path, language=self.config.agent.language
        )
        stt_ms = (time.perf_counter() - t_stt_start) * 1000.0

        t_llm_start = time.perf_counter()
        assistant_text = self.agent.respond(user_text)
        llm_ms = (time.perf_counter() - t_llm_start) * 1000.0

        turn_idx = len(self.turn_results) + 1
        t_tts_start = time.perf_counter()
        out_file = self.output_dir / f"turn_{turn_idx:02d}_agent.mp3"
        saved_path = self.tts.synthesize(assistant_text, out_file)
        tts_ms = (time.perf_counter() - t_tts_start) * 1000.0

        total_ms = (time.perf_counter() - t_start) * 1000.0
        result = TurnResult(
            turn_index=turn_idx,
            user_text=user_text,
            assistant_text=assistant_text,
            audio_output_path=str(saved_path),
            stt_ms=round(stt_ms, 2),
            llm_ms=round(llm_ms, 2),
            tts_ms=round(tts_ms, 2),
            total_ms=round(total_ms, 2),
        )
        self.turn_results.append(result)
        return result

    def export_transcript(self, target_dir: str | Path | None = None) -> tuple[Path, Path]:
        """Save session transcript and latency metrics as JSON and Markdown."""
        dest = Path(target_dir) if target_dir else self.output_dir
        dest.mkdir(parents=True, exist_ok=True)

        json_path = dest / "transcript.json"
        md_path = dest / "transcript.md"

        payload = {
            "session_id": self.session_id,
            "agent": asdict(self.config.agent),
            "metadata": self.agent.call_metadata,
            "history": [asdict(t) for t in self.agent.history],
            "metrics": [asdict(r) for r in self.turn_results],
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        lines = [
            f"# Call Transcript — Session `{self.session_id}`",
            "",
            f"- **Agent**: {self.config.agent.name} ({self.config.agent.company})",
            f"- **Started**: {self.agent.call_metadata.get('started_at')}",
            f"- **Caller Intent**: {self.agent.call_metadata.get('caller_intent') or 'general'}",
            "",
            "## Conversation",
            "",
        ]
        for turn in self.agent.history:
            speaker = "Agent" if turn.role == "assistant" else "Caller"
            lines.append(f"**{speaker}**: {turn.content}  ")
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        return json_path, md_path
