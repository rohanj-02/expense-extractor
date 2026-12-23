"""
demo/record_agent.py — Record a real local model working through the demo's uncertain rows, so
`make demo` can replay it without a model.

    make demo-record            # needs Ollama and the agent's model (AGENT_MODEL)

Runs the demo, then investigates its uncertain rows live and saves only the model's turns
(which tools it called and what it concluded) to demo/agent_replay.json. On replay the tools
run for real and every check in core/agent.py applies, so a recording cannot invent a result.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
REPLAY = "demo/agent_replay.json"


def record_here() -> None:
    """Inside a demo workspace: investigate every run live and write the recording."""
    from core.agent import run_agent
    from core.llm import Recorder, get_agent_backend
    rec = Recorder(get_agent_backend())
    if not rec.available():
        raise SystemExit(f"{rec.model} is not available in Ollama.")
    for staged in sorted((REPO / "data" / "runs").glob("*/staged.jsonl")):
        print(json.dumps(run_agent(staged.parent, backend=rec, redo=True)), file=sys.stderr)
    rec.save(REPO / REPLAY)


def main() -> None:
    from demo.run_demo import _sh, run_demo
    wd = REPO / ".demo"
    if wd.exists():
        shutil.rmtree(wd)
    run_demo(wd)
    os.environ["DEMO_AGENT_LIVE"] = "1"
    _sh(wd, "-m", "demo.record_agent", "--here")
    shutil.copy2(wd / REPLAY, REPO / REPLAY)
    print(f"Recorded {REPLAY}. Run `make demo` to see it.")


if __name__ == "__main__":
    record_here() if "--here" in sys.argv else main()
