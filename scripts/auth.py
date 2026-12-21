#!/usr/bin/env python3
"""
scripts/auth.py — `make auth` entry point.

Runs the one-time (and weekly, in Testing mode) Gmail OAuth consent flow.
Read-only scope only (gmail.readonly). Opens a browser; on success writes
data/token.json.
"""

import sys
from pathlib import Path

# Ensure the project root is importable when run as `python scripts/auth.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from connectors.google_auth import run_auth_flow  # noqa: E402

if __name__ == "__main__":
    run_auth_flow()
