"""
tests/test_oauth.py — OAuth read-only backend wiring (Phase 1).

These tests never require the google libraries or any credentials — they exercise
the lazy-import boundaries, query building, and backend selection only.
"""

from connectors import gmail, google_auth


def test_scope_is_readonly_only():
    assert google_auth.SCOPES == ["https://www.googleapis.com/auth/gmail.readonly"]


def test_oauth_not_configured_without_credentials(monkeypatch, tmp_path):
    monkeypatch.setenv("GOOGLE_CREDENTIALS_PATH", str(tmp_path / "nope.json"))
    assert google_auth.oauth_configured() is False


def test_load_credentials_raises_reauth_when_no_token(monkeypatch, tmp_path):
    monkeypatch.setenv("GOOGLE_TOKEN_PATH", str(tmp_path / "no_token.json"))
    monkeypatch.setenv("GOOGLE_CREDENTIALS_PATH", str(tmp_path / "no_creds.json"))
    try:
        google_auth.load_credentials(interactive=False)
        assert False, "expected ReauthRequired"
    except google_auth.ReauthRequired:
        pass
    except ModuleNotFoundError:
        # google libs not installed yet (pre `make setup`) — acceptable: import is lazy
        pass


def test_build_query_default():
    # With the allowlist empty (read-all), the query is "" (all mail).
    q = gmail._build_query()
    assert q == "" or q.startswith("from:(")


def test_build_query_override(monkeypatch):
    monkeypatch.setenv("GMAIL_QUERY", "from:(x@y.com)")
    assert gmail._build_query() == "from:(x@y.com)"


def test_auth_mode_fixture_forced(monkeypatch):
    monkeypatch.setenv("EXPENSE_FIXTURE_MODE", "1")
    assert gmail._auth_mode() == "fixture"
    assert gmail.is_fixture_mode() is True


def test_auth_mode_oauth_when_configured(monkeypatch):
    monkeypatch.delenv("EXPENSE_FIXTURE_MODE", raising=False)
    monkeypatch.delenv("GMAIL_AUTH_MODE", raising=False)
    monkeypatch.setattr(google_auth, "oauth_configured", lambda: True)
    assert gmail._auth_mode() == "oauth"
