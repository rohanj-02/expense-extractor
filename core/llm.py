"""
core/llm.py — Schema-constrained LLM backends for the last tier of the categorizer.

The model is asked for JSON that must match a schema whose only field is
`category`, an enum of the allowed category names. Ollama enforces the schema
while decoding (the `format` field), and `parse_category_reply` validates the
reply against the same schema, so a reply outside the closed set is rejected and
the row stays uncategorized for the human to tag at sign-off.

Backends (env `LLM_BACKEND`):
  ollama (default)  local Ollama server (OLLAMA_HOST, OLLAMA_MODEL); skipped if not running
  mock              replays recorded replies from LLM_MOCK_FIXTURES ({descriptor: category});
                    used by `make demo`, tests and CI, so they need no model and no network
  off               no LLM tier
"""
from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path
from typing import Optional, Protocol

DEFAULT_MODEL = "llama3.2"
DEFAULT_HOST = "http://localhost:11434"


def category_schema(categories: list[str]) -> dict:
    """JSON schema for a reply that names exactly one allowed category."""
    return {
        "type": "object",
        "properties": {"category": {"type": "string", "enum": sorted(set(categories))}},
        "required": ["category"],
        "additionalProperties": False,
    }


def parse_category_reply(text: str, categories: list[str]) -> Optional[str]:
    """Return the category if `text` is JSON matching category_schema(categories), else None."""
    try:
        obj = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(obj, dict) or set(obj) != {"category"}:
        return None
    cat = obj["category"]
    return cat if isinstance(cat, str) and cat in set(categories) else None


class LLMBackend(Protocol):
    name: str

    def available(self) -> bool: ...

    def generate(self, prompt: str, schema: dict, key: str) -> str: ...


class OllamaBackend:
    name = "ollama"

    def __init__(self, model: str = DEFAULT_MODEL, host: str = DEFAULT_HOST, timeout: float = 30):
        self.model, self.host, self.timeout = model, host.rstrip("/"), timeout
        self._available: Optional[bool] = None

    def available(self) -> bool:
        if self._available is None:
            try:
                with urllib.request.urlopen(f"{self.host}/api/tags", timeout=2) as resp:
                    self._available = resp.status == 200
            except Exception:
                self._available = False
        return self._available

    def generate(self, prompt: str, schema: dict, key: str) -> str:
        body = json.dumps({
            "model": self.model,
            "prompt": prompt,
            "format": schema,                            # constrained decoding
            "stream": False,
            "options": {"temperature": 0, "seed": 42},   # must be under options
        }).encode()
        req = urllib.request.Request(
            f"{self.host}/api/generate", data=body,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode()).get("response", "").strip()


class MockBackend:
    """Replays recorded replies keyed by transaction descriptor. A miss returns '{}'."""

    name = "mock"

    def __init__(self, fixtures_path: Optional[Path]):
        self._replies: dict[str, str] = {}
        if fixtures_path and Path(fixtures_path).exists():
            self._replies = json.loads(Path(fixtures_path).read_text(encoding="utf-8"))

    def available(self) -> bool:
        return True

    def generate(self, prompt: str, schema: dict, key: str) -> str:
        cat = self._replies.get(key)
        return json.dumps({"category": cat}) if cat else "{}"


def get_backend() -> Optional[LLMBackend]:
    kind = os.environ.get("LLM_BACKEND", "ollama").strip().lower()
    if kind == "off":
        return None
    if kind == "mock":
        fx = os.environ.get("LLM_MOCK_FIXTURES", "")
        return MockBackend(Path(fx) if fx else None)
    return OllamaBackend(
        model=os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL),
        host=os.environ.get("OLLAMA_HOST", DEFAULT_HOST),
    )
