"""LLM backends. Pick one with LLM_BACKEND=claude or LLM_BACKEND=ollama.

Both expose the same method, `complete(system, user) -> str`, so the rest
of the app never needs to know which model is answering.

References:
- Anthropic Python SDK: https://platform.claude.com/docs/en/cli-sdks-libraries/sdks/python
- Ollama chat API:      https://github.com/ollama/ollama/blob/main/docs/api.md
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Protocol


class Backend(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


class ClaudeBackend:
    """Anthropic API. Reads ANTHROPIC_API_KEY from the environment."""

    def __init__(self, model: str | None = None, max_tokens: int = 1024):
        from anthropic import Anthropic  # imported here so Ollama-only users don't need it

        self.model = model or os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5")
        self.max_tokens = max_tokens
        self.name = f"claude:{self.model}"
        self.client = Anthropic()  # api_key defaults to os.environ["ANTHROPIC_API_KEY"]

    def complete(self, system: str, user: str) -> str:
        message = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in message.content if b.type == "text")


class OllamaBackend:
    """Local model via Ollama. Nothing leaves the machine."""

    def __init__(self, model: str | None = None, host: str | None = None, timeout: int = 300):
        self.model = model or os.environ.get("OLLAMA_MODEL", "llama3.2")
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout
        self.name = f"ollama:{self.model}"

    def complete(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"temperature": 0},  # compliance answers should be repeatable
        }
        req = urllib.request.Request(
            f"{self.host}/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
                data = json.loads(resp.read())
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"Could not reach Ollama at {self.host} ({e}). Is `ollama serve` running, "
                f"and have you pulled the model with `ollama pull {self.model}`?"
            ) from e
        return data["message"]["content"]


def get_backend(name: str | None = None) -> Backend:
    name = (name or os.environ.get("LLM_BACKEND", "claude")).lower()
    if name == "claude":
        return ClaudeBackend()
    if name == "ollama":
        return OllamaBackend()
    raise ValueError(f"Unknown LLM_BACKEND '{name}'. Use 'claude' or 'ollama'.")
