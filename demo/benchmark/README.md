# Synthetic agent benchmark

**Everything here is invented**, by `demo/benchmark.py`. It shows what the agent is for, on data you can read.
It is **not** evidence of accuracy on real expenses: whoever writes the data decides how hard it is, and here
almost every hard row has something in the mailbox or the history that explains it. Real-data results are in
the [main README](../../README.md#does-it-work-on-real-data).

| File | What it is |
|---|---|
| `train.jsonl` | January to May: the labelled history the categorizer learns from and the agent can search |
| `test.jsonl` | June: 100 labelled rows. `kind` says what each one tests. The labels are used only for scoring |
| `emails.jsonl` | Receipts for some test rows, plus bank alerts and offers that explain nothing |
| `agent_replay.json` | The local model's recorded turns. Its searches run for real on replay |
| `agent_first_replay.json` | The same, when only ten generic keyword rules run before the agent |

```bash
uv run python -m demo.benchmark                 # rewrite the three data files (same bytes every time)
uv run python -m demo.benchmark --score         # score with the recording
uv run python -m demo.benchmark --score --live  # score with your local model, and record its turns
uv run python -m demo.benchmark --score --first # start from the keyword rules instead of the full categorizer
```

Three test rows have no evidence anywhere, by design: the right behaviour is to decline. So the best possible score
is 97%.
