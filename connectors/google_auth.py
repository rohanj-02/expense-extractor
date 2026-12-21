"""
connectors/google_auth.py — Google OAuth (read-only Gmail) credential management.

Locked decision: Gmail access uses OAuth 2.0 with the `gmail.readonly` scope.
This is SERVER-ENFORCED read-only — the credential physically cannot send, delete,
or modify mail. No App Password, no IMAP write surface.

Files (paths overridable via env):
  GOOGLE_CREDENTIALS_PATH  (default config/credentials.json)
      OAuth *client secret* downloaded from Google Cloud Console (Desktop app type).
  GOOGLE_TOKEN_PATH        (default data/token.json)
      Stored access + refresh token, created by `make auth` (chmod 600).
      In an OAuth app left in "Testing" publishing status the refresh token expires
      after ~7 days → re-run `make auth` to mint a fresh one.

The google libraries are imported lazily inside functions, so importing this
module never requires them — fixture mode and the test suite work without them.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent

# Read-only. Do not widen this scope.
SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]


def _credentials_path() -> Path:
    return Path(
        os.environ.get("GOOGLE_CREDENTIALS_PATH", PROJECT_ROOT / "config" / "credentials.json")
    )


def _token_path() -> Path:
    return Path(os.environ.get("GOOGLE_TOKEN_PATH", PROJECT_ROOT / "data" / "token.json"))


def oauth_configured() -> bool:
    """True if an OAuth client-secret file is present (so the oauth backend is usable)."""
    return _credentials_path().exists()


def has_token() -> bool:
    return _token_path().exists()


class ReauthRequired(RuntimeError):
    """Raised when no valid credentials exist and interactive consent (`make auth`) is needed."""


def _save_token(creds) -> None:
    token_path = _token_path()
    token_path.parent.mkdir(parents=True, exist_ok=True)
    token_path.write_text(creds.to_json(), encoding="utf-8")
    try:
        os.chmod(token_path, 0o600)
    except OSError:
        pass


def load_credentials(interactive: bool = False):
    """
    Return valid read-only Gmail credentials, refreshing or re-consenting as needed.

    interactive=False (pipeline runs): load token.json, silently refresh with the
      refresh token if expired. If no token exists or refresh fails (e.g. the 7-day
      Testing-mode expiry), raise ReauthRequired telling the user to run `make auth`.
    interactive=True (`make auth`): run the local-server consent flow and persist
      the token.
    """
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request

    token_path = _token_path()
    creds = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)

    if creds and creds.valid:
        return creds

    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            _save_token(creds)
            return creds
        except Exception as e:  # refresh token revoked or expired (7-day Testing limit)
            if not interactive:
                raise ReauthRequired(
                    f"Gmail token refresh failed ({e}). The refresh token likely expired "
                    "(7-day limit for OAuth apps in 'Testing' status). Re-run `make auth`."
                ) from e

    if not interactive:
        raise ReauthRequired(
            "No valid Gmail OAuth token. Run `make auth` to authorize (read-only)."
        )

    # Interactive consent (installed-app / loopback flow)
    from google_auth_oauthlib.flow import InstalledAppFlow

    cred_path = _credentials_path()
    if not cred_path.exists():
        raise FileNotFoundError(
            f"OAuth client secret not found at {cred_path}. Download it from Google Cloud "
            "Console → APIs & Services → Credentials → OAuth client ID (Desktop app), "
            "and save the JSON there. See README."
        )
    flow = InstalledAppFlow.from_client_secrets_file(str(cred_path), SCOPES)
    # Desktop-app clients accept any loopback port (port=0 = random) with no
    # registered redirect URI. For a "Web application" client set OAUTH_PORT to a
    # port whose `http://localhost:<port>/` is a registered redirect URI.
    port = int(os.environ.get("OAUTH_PORT", "0") or "0")
    # access_type=offline + prompt=consent guarantees a refresh token is returned.
    creds = flow.run_local_server(port=port, access_type="offline", prompt="consent")
    _save_token(creds)
    return creds


def build_gmail_service(creds):
    """Return an authorized read-only Gmail API service."""
    from googleapiclient.discovery import build

    return build("gmail", "v1", credentials=creds, cache_discovery=False)


def run_auth_flow() -> None:
    """Entry point for `make auth`: force interactive consent, save token, verify."""
    creds = load_credentials(interactive=True)
    service = build_gmail_service(creds)
    profile = service.users().getProfile(userId="me").execute()
    print(f"✓ Authorized (read-only) for {profile.get('emailAddress')}.")
    print(f"  Token saved to {_token_path()} (chmod 600).")
    print(
        "  Note: in 'Testing' publishing status this refresh token expires in ~7 days — "
        "re-run `make auth` then."
    )


if __name__ == "__main__":
    run_auth_flow()
