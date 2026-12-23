"""Tests for the schema-constrained LLM tier (core/llm.py). No network: Ollama is monkeypatched."""
from __future__ import annotations

import io
import json

import pytest

from core import llm

CATS = ["Transport", "Food", "Groceries"]


def test_schema_enum():
    schema = llm.category_schema(CATS)
    assert schema["type"] == "object"
    assert schema["required"] == ["category"]
    assert schema["properties"]["category"]["enum"] == sorted(CATS)
    assert schema["additionalProperties"] is False


def test_parse_valid():
    assert llm.parse_category_reply('{"category": "Food"}', CATS) == "Food"


@pytest.mark.parametrize("reply", [
    '{"category": "Rent"}',          # not in the enum
    "Food",                          # prose, not JSON
    '{"cat": "Food"}',               # wrong key
    '["Food"]',                      # wrong shape
    "",
])
def test_parse_rejects_bad_replies(reply):
    assert llm.parse_category_reply(reply, CATS) is None


def test_mock_replay(tmp_path, monkeypatch):
    fx = tmp_path / "llm_fixtures.json"
    fx.write_text(json.dumps({"NEW CAFE 42": "Food"}))
    monkeypatch.setenv("LLM_BACKEND", "mock")
    monkeypatch.setenv("LLM_MOCK_FIXTURES", str(fx))
    backend = llm.get_backend()
    assert backend is not None and backend.name == "mock" and backend.available()
    schema = llm.category_schema(CATS)
    assert llm.parse_category_reply(backend.generate("p", schema, key="NEW CAFE 42"), CATS) == "Food"
    # A miss returns a reply that fails validation, so the row stays uncategorized.
    assert llm.parse_category_reply(backend.generate("p", schema, key="UNKNOWN"), CATS) is None


def test_backend_off(monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "off")
    assert llm.get_backend() is None


def test_ollama_request_uses_format_and_options(monkeypatch):
    sent = {}

    class _Resp(io.BytesIO):
        status = 200
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=0):
        sent["url"] = req.full_url
        sent["body"] = json.loads(req.data.decode())
        return _Resp(json.dumps({"response": '{"category": "Transport"}'}).encode())

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    backend = llm.OllamaBackend(model="llama3.2", host="http://localhost:11434")
    schema = llm.category_schema(CATS)
    reply = backend.generate("prompt", schema, key="x")
    assert sent["url"].endswith("/api/generate")
    assert sent["body"]["format"] == schema
    assert sent["body"]["options"]["temperature"] == 0
    assert sent["body"]["options"]["seed"] == 42
    assert "temperature" not in sent["body"]  # top-level temperature is ignored by Ollama
    assert llm.parse_category_reply(reply, CATS) == "Transport"


def test_unavailable_backend_returns_none(monkeypatch):
    def boom(*a, **k):
        raise OSError("connection refused")
    monkeypatch.setattr(llm.urllib.request, "urlopen", boom)
    backend = llm.OllamaBackend(model="llama3.2", host="http://localhost:11434")
    assert backend.available() is False


def test_classifier_uses_backend(tmp_path, monkeypatch):
    from core.categorize import OllamaClassifier
    fx = tmp_path / "llm_fixtures.json"
    fx.write_text(json.dumps({"NEW CAFE 42": "Food"}))
    monkeypatch.setenv("LLM_BACKEND", "mock")
    monkeypatch.setenv("LLM_MOCK_FIXTURES", str(fx))
    clf = OllamaClassifier(cache_dir=tmp_path / "cache")
    clf.set_categories(CATS)
    out = clf.classify("NEW CAFE 42")
    assert out["category"] == "Food" and out["tier"] == "llm"
    assert out["provenance"]["backend"] == "mock"
    assert clf.classify("SOMETHING ELSE") is None


def test_a_turn_that_was_cut_off_or_garbled_is_asked_again_without_thinking(monkeypatch):
    sent = []

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=0):
        sent.append(json.loads(req.data.decode()))
        if len(sent) == 1:
            raise llm.urllib.error.HTTPError(req.full_url, 500, "bad tool call", {}, None)
        done = "length" if len(sent) == 3 else "stop"
        return _Resp(json.dumps({"message": {"role": "assistant", "content": "ok"}, "done_reason": done}).encode())

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    chat = llm.OllamaChat(model="some-model", think="on")
    assert chat.chat([], [])["content"] == "ok" and [b["think"] for b in sent] == [True, False]
    assert chat.chat([], [])["content"] == "ok" and [b["think"] for b in sent] == [True, False, True, False]
