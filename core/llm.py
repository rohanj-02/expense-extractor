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

The agent for uncertain rows (core/agent.py) needs a conversation with tools rather than one
constrained reply. Its backends (env `AGENT_BACKEND`) are at the bottom of this file:
  ollama (default)  local /api/chat with tool calling (OLLAMA_HOST, AGENT_MODEL, AGENT_THINK)
  replay            recorded model turns from AGENT_REPLAY, for `make demo` and CI
  off               no agent
"""
from __future__ import annotations

import json
import os
import urllib.error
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


# ---------------------------------------------------------------------------
# Tool-calling chat, for core/agent.py
# ---------------------------------------------------------------------------

DEFAULT_AGENT_MODEL = "qwen3.6"
RETRY_TEMPERATURE = 0.4   # at 0 a model repeats the same broken call
MAX_TURN_TOKENS = 3000    # thinking included; a turn cut off here is asked again without thinking


class OllamaChat:
    """One assistant turn from a local Ollama model that supports tool calling."""

    name = "ollama"

    def __init__(self, model: str = DEFAULT_AGENT_MODEL, host: str = DEFAULT_HOST, timeout: float = 180,
                 think: str = "", max_tokens: int = MAX_TURN_TOKENS, context: int = 16384):
        self.model, self.host, self.timeout = model, host.rstrip("/"), timeout
        self.max_tokens, self.context = max_tokens, context
        # How much a reasoning model may think: "low" / "medium" / "high", "on" / "off", "" = its default.
        self.think = {"on": True, "off": False}.get(think, think)

    def available(self) -> bool:
        """True if the server is up and has the model."""
        try:
            with urllib.request.urlopen(f"{self.host}/api/tags", timeout=2) as resp:
                names = {m.get("name") for m in json.loads(resp.read()).get("models", [])}
        except Exception:
            return False
        return self.model in names or f"{self.model}:latest" in names

    def chat(self, messages: list[dict], tools: list[dict], key: str = "", step: int = 0) -> dict:
        try:
            msg, cut_off = self._turn(messages, tools, self.think)
        except urllib.error.HTTPError as exc:            # Ollama answers 500 to a tool call it cannot parse
            if exc.code != 500:
                raise
            msg, cut_off = {}, True
        if cut_off and not msg.get("tool_calls"):
            calmer = self.think if self.think in ("", False) else "low" if self.model.startswith(("gpt-oss", "muse")) else False
            msg, _ = self._turn(messages, tools, calmer, temperature=RETRY_TEMPERATURE)
        return msg

    def _turn(self, messages: list[dict], tools: list[dict], think, temperature: float = 0) -> tuple[dict, bool]:
        """One reply, and whether it hit the length limit: a small model can think in circles."""
        body = json.dumps({
            "model": self.model, "messages": messages, "tools": tools, "stream": False,
            "options": {"temperature": temperature, "seed": 42, "num_ctx": self.context, "num_predict": self.max_tokens},
            **({"think": think} if think != "" else {}),
        }).encode()
        req = urllib.request.Request(f"{self.host}/api/chat", data=body,
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            reply = json.loads(resp.read().decode())
        return reply["message"], reply.get("done_reason") == "length"


class ReplayChat:
    """Replays recorded assistant turns: {"model": ..., "turns": {descriptor: [message, ...]}}.
    Only the model is recorded. The tools run for real, and the checks apply as usual."""

    name = "replay"

    def __init__(self, path: Optional[Path]):
        data = json.loads(Path(path).read_text(encoding="utf-8")) if path and Path(path).exists() else {}
        self.model = f'{data.get("model", "?")} (recorded)'
        self._turns: dict[str, list[dict]] = data.get("turns", {})

    def available(self) -> bool:
        return bool(self._turns)

    def chat(self, messages: list[dict], tools: list[dict], key: str = "", step: int = 0) -> dict:
        turns = self._turns.get(key, [])
        if step < len(turns):
            return turns[step]
        return {"role": "assistant", "content": "", "tool_calls": [{"function": {
            "name": "no_suggestion", "arguments": {"reason": "No recorded investigation for this row."}}}]}


class Recorder:
    """An OllamaChat that remembers each turn, without the model's private reasoning, for ReplayChat."""

    def __init__(self, inner):
        self.inner, self.name, self.model, self.turns = inner, inner.name, inner.model, {}

    def available(self) -> bool:
        return self.inner.available()

    def chat(self, messages, tools, key="", step=0):
        msg = self.inner.chat(messages, tools, key=key, step=step)
        turn = {"role": "assistant", "content": msg.get("content", "")}
        if msg.get("tool_calls"):
            turn["tool_calls"] = [{"function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}}
                                  for c in msg["tool_calls"]]
        self.turns.setdefault(key, []).append(turn)
        return msg

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"model": self.model, "turns": self.turns}, indent=1, ensure_ascii=False) + "\n",
                              encoding="utf-8")


def _default_think(model: str) -> str:
    """The setting each model family scored best with, or its own default."""
    return "low" if model.startswith(("gpt-oss", "muse")) else "off" if model.startswith("qwen3.6") else ""


def get_agent_backend():
    kind = os.environ.get("AGENT_BACKEND", "ollama").strip().lower()
    if kind == "off":
        return None
    if kind == "replay":
        fx = os.environ.get("AGENT_REPLAY", "")
        return ReplayChat(Path(fx) if fx else None)
    model = os.environ.get("AGENT_MODEL", DEFAULT_AGENT_MODEL)
    return OllamaChat(model=model, host=os.environ.get("OLLAMA_HOST", DEFAULT_HOST),
                      think=os.environ.get("AGENT_THINK", _default_think(model)))


def get_learner_backend():
    """The model that writes the rulebook (core/rulebook.py): LEARNER_MODEL, or the agent's own model."""
    model = os.environ.get("LEARNER_MODEL") or os.environ.get("AGENT_MODEL", DEFAULT_AGENT_MODEL)
    return OllamaChat(model=model, host=os.environ.get("OLLAMA_HOST", DEFAULT_HOST), timeout=900, max_tokens=12000,
                      context=32768, think=os.environ.get("LEARNER_THINK", _default_think(model)))
