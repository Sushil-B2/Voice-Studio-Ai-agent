"""Conversational AI calling agent core logic."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from voice_studio_agent.config import AgentConfig, LLMConfig


@dataclass
class CallTurn:
    role: str  # "user" | "assistant" | "system"
    content: str
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class VoiceCallAgent:
    """Stateful AI calling agent with OpenRouter/OpenAI support and offline mock mode."""

    def __init__(
        self,
        agent_config: AgentConfig | None = None,
        llm_config: LLMConfig | None = None,
    ) -> None:
        self.agent_config = agent_config or AgentConfig()
        self.llm_config = llm_config or LLMConfig()
        self.history: list[CallTurn] = []
        self.call_metadata: dict[str, Any] = {
            "started_at": datetime.now(timezone.utc).isoformat(),
            "caller_intent": None,
            "turns": 0,
        }
        self._client = None

    def start_call(self) -> str:
        """Reset conversation state and return the agent's opening greeting."""
        self.history = [
            CallTurn(role="assistant", content=self.agent_config.greeting)
        ]
        self.call_metadata = {
            "started_at": datetime.now(timezone.utc).isoformat(),
            "caller_intent": None,
            "turns": 0,
        }
        return self.agent_config.greeting

    def _resolve_provider(self) -> tuple[str, str | None, str | None]:
        """Return (provider, api_key, base_url)."""
        provider = self.llm_config.provider.lower().strip()
        openrouter_key = os.getenv("OPENROUTER_API_KEY")
        openai_key = os.getenv("OPENAI_API_KEY")

        if provider == "mock":
            return "mock", None, None

        if provider == "openrouter" or (provider == "auto" and openrouter_key):
            if openrouter_key:
                base_url = (
                    self.llm_config.base_url or self.llm_config.openrouter_base_url
                )
                return "openrouter", openrouter_key, base_url

        if provider == "openai" or (provider == "auto" and openai_key):
            if openai_key:
                return "openai", openai_key, self.llm_config.base_url or None

        return "mock", None, None

    def _get_client(self) -> tuple[str, Any]:
        provider, api_key, base_url = self._resolve_provider()
        if provider == "mock" or not api_key:
            return "mock", None

        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError:
                return "mock", None
            kwargs: dict[str, Any] = {"api_key": api_key}
            if base_url:
                kwargs["base_url"] = base_url
            self._client = OpenAI(**kwargs)
        return provider, self._client

    def _build_messages(self) -> list[dict[str, str]]:
        system_content = self.agent_config.system_prompt.strip()
        max_msgs = self.agent_config.max_history_turns * 2
        recent_history = self.history[-max_msgs:] if max_msgs > 0 else self.history
        messages = [{"role": "system", "content": system_content}]
        messages.extend(
            {"role": turn.role, "content": turn.content} for turn in recent_history
        )
        return messages

    def _mock_reply(self, user_text: str) -> str:
        """Deterministic offline fallback when no API key is configured."""
        lower = user_text.lower()
        if any(word in lower for word in ("book", "appointment", "schedule", "demo")):
            self.call_metadata["caller_intent"] = "booking"
            return (
                "I would be happy to help you schedule a call or demo. "
                "What day and time works best for you?"
            )
        if any(word in lower for word in ("price", "pricing", "cost", "plan")):
            self.call_metadata["caller_intent"] = "pricing"
            return (
                "We offer flexible starter and studio plans based on call minutes. "
                "Would you like me to connect you with our team for a custom quote?"
            )
        if any(word in lower for word in ("bye", "goodbye", "thanks", "thank you")):
            self.call_metadata["caller_intent"] = "closing"
            return (
                f"Thank you for calling {self.agent_config.company}. "
                "Have a wonderful day!"
            )
        return (
            f"Thanks for sharing that. This is {self.agent_config.name} from "
            f"{self.agent_config.company} running in demo mode. "
            "Could you tell me your name and how we can assist you today?"
        )

    def respond(self, user_text: str) -> str:
        """Process one caller utterance and return the spoken assistant reply."""
        cleaned = user_text.strip()
        if not cleaned:
            return "I did not catch that clearly. Could you please repeat?"

        self.history.append(CallTurn(role="user", content=cleaned))
        self.call_metadata["turns"] += 1

        provider, client = self._get_client()
        if provider == "mock" or client is None:
            reply = self._mock_reply(cleaned)
        else:
            model = self.llm_config.model
            if provider == "openai" and model.startswith("openai/"):
                model = model.split("/", 1)[1]
            response = client.chat.completions.create(
                model=model,
                messages=self._build_messages(),
                temperature=self.agent_config.temperature,
                max_tokens=self.agent_config.max_tokens,
            )
            reply = (
                response.choices[0].message.content or ""
            ).strip() or "I am here, please go ahead."

        self.history.append(CallTurn(role="assistant", content=reply))
        return reply
