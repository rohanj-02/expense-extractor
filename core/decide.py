"""
core/decide.py — A second opinion from a small decision model, with a probability that means something.

Decision models (the "Jev" kind) do not write text. They read a situation and a list of options once, and
return a probability for every option. They cannot search, so they do not replace the agent (core/agent.py):
they get the agent's first look and answer in one step. What they add is calibration. A language model's own
"high confidence" is a word; this is a number that can be checked against how often it was right.

What the second opinion does, and does not do:
  - It never overrules the agent. Its answer and probability are stored next to the suggestion (`second`).
  - Agreement or doubt moves the confidence: a sure second model that disagrees makes any suggestion "low".
  - When the agent finds nothing, its best option is offered as a low-confidence guess, marked as such.
  - Nothing is approved by it. The person still decides every row.

Off unless DECISION_MODEL is set. `make decision-model` prepares one that Ollama can run.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from datetime import date
from typing import Optional

from core.llm import DEFAULT_HOST

PER_QUESTION = 24         # these models are trained on up to about this many options
KEEP = 6                  # with more categories: the best of each part meet in a final question
SURE = 0.95
GUESS = 0.4               # below this its best option is no better than a coin toss

INSTRUCTIONS = ("Which category would this person file this bank statement line under? Payments to the same payee are filed the "
                "same way as last time. A receipt for the same amount shows what was bought. A line that is only a person's name "
                "is usually a ride or a small shop.")


class DecisionModel:
    """Ollama's endpoint for decision models: one pass, a probability per option."""

    def __init__(self, model: str, host: str = DEFAULT_HOST, timeout: float = 60):
        self.model, self.host, self.timeout = model, host.rstrip("/"), timeout

    def ask(self, state: dict, options: dict[str, str]) -> dict[str, float]:
        body = json.dumps({"model": self.model, "state": state, "questions": {"category": {
            "type": "choice", "instructions": INSTRUCTIONS, "criteria": options}}}, ensure_ascii=False).encode()
        req = urllib.request.Request(f"{self.host}/v1/systemone", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read())["answers"]["category"]["probabilities"]


def _with_weekday(day: str) -> str:
    try:
        return f"{day} ({date.fromisoformat(day[:10]).strftime('%A')})"
    except ValueError:
        return day


def choose(model, row: dict, look: dict, categories: dict[str, str]) -> Optional[dict]:
    """{category, p} for one row, or None if the model fails: a second opinion is never needed to go on.
    `categories` maps each name to a short description. The ones named in the evidence are asked first."""
    state = {"bank_line": row.get("descriptor", ""), "amount": f'{row.get("amount")} {row.get("currency") or ""}'.strip(),
             "date": _with_weekday(row.get("date_iso") or ""), "type": row.get("type"), "what_is_known": {k: v for k, v in look.items() if v}}
    seen = json.dumps(look, ensure_ascii=False)
    order = sorted(categories, key=lambda c: json.dumps(c, ensure_ascii=False) not in seen)   # stable: most used first
    parts = [order[i:i + PER_QUESTION] for i in range(0, len(order), PER_QUESTION)]
    if len(parts) > 1 and len(parts[-1]) == 1:
        parts[-1].insert(0, parts[-2].pop())                         # one option is not a question
    pick = lambda names: {c: categories[c] or c for c in names}  # noqa: E731   an empty description is refused
    try:
        if not order or len(order) == 1:
            return None
        if len(parts) > 1:
            finalists = []
            for part in parts:
                p = model.ask(state, pick(part))
                finalists += sorted(p, key=p.get, reverse=True)[:KEEP]
            order = finalists
        p = model.ask(state, pick(order))
    except Exception as e:
        print(f"decision model {getattr(model, 'model', '?')} failed, no second opinion: {e}", file=sys.stderr)
        return None
    best = max(p, key=p.get)
    return {"category": best, "p": round(float(p[best]), 3), "model": getattr(model, "model", "?")}


def get_decision_model() -> Optional[DecisionModel]:
    name = os.environ.get("DECISION_MODEL", "")
    return DecisionModel(name, os.environ.get("OLLAMA_HOST", DEFAULT_HOST)) if name else None
