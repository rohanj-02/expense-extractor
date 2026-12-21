"""
tests/conftest.py — hermetic test defaults.

OAuth was wired (gmail.readonly) AFTER the Phase 1/2 tests were written. On any dev
machine that has run `make auth`, `config/credentials.json` exists, so
`gmail._auth_mode()` now auto-detects the "oauth" backend — and the fixture-driven
tests stop reading `tests/fixtures/emails/`, fetching live/empty data instead.

This autouse fixture restores the assumption those tests were written under: no
ambient Gmail credentials, so the default backend is offline fixture mode. Every
test is deterministic and never touches the network unless it explicitly opts in.
Tests that exercise a specific backend (e.g. test_oauth) override these via their
own monkeypatch, which runs after this fixture and wins.
"""

import pytest


@pytest.fixture(autouse=True)
def _hermetic_gmail_env(monkeypatch):
    # Point credential paths at nonexistent files → oauth_configured() is False and
    # no IMAP creds are present → _auth_mode() falls back to fixture mode.
    monkeypatch.setenv("GOOGLE_CREDENTIALS_PATH", "/nonexistent/credentials.json")
    monkeypatch.setenv("GOOGLE_TOKEN_PATH", "/nonexistent/token.json")
    monkeypatch.delenv("GMAIL_USER", raising=False)
    monkeypatch.delenv("GMAIL_APP_PASSWORD", raising=False)
    monkeypatch.delenv("GMAIL_AUTH_MODE", raising=False)
    monkeypatch.delenv("EXPENSE_FIXTURE_MODE", raising=False)
    monkeypatch.delenv("GMAIL_QUERY", raising=False)
    yield
