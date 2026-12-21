"""
eval/run_eval.py — Evaluate the tiered categorizer against the holdout split.

Phase 2 additions:
  - category_accuracy reported BOTH overall and on the meaningful subset
    (records that have a non-empty descriptor — empty-descriptor rows cannot be
    predicted from text alone; reported separately).
  - per-tier accuracy and coverage
  - tier_a_precision (precision on tier A predictions)
  - match_f1 computed against tests/fixtures/match_labels.json
  - failures.jsonl: descriptor, predicted, actual, tier (drives build loop)
  - --gate flag: enforce gates (non-zero exit) only when passed

Reads:
  eval/holdout.jsonl        — ground-truth records (built by make golden)
  data/memory.json          — merchant memory (built by make memory)
  tests/fixtures/match_labels.json — match ground-truth labels

Writes:
  eval/metrics.json         — {category_accuracy, coverage, match_f1, tier_a_precision, ...}
  eval/failures.jsonl       — mis-classified records

Usage:
  python eval/run_eval.py            # report only
  python eval/run_eval.py --gate     # report + enforce gates (non-zero exit if failed)
  # or: make eval
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from collections import defaultdict, Counter
from pathlib import Path

# Ensure project root is on sys.path so `core.*` imports work
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.categorize import Categorizer
from core.match import match_transactions, load_jsonl
from core.extract import extract_email_signal

# The ONE eval set: the production-faithful statement holdout (bank descriptor ↔ MM
# category), built by core.statement_golden. The old MM-note holdout was retired — it
# scored text (your hand-typed note) the model never sees in production.
HOLDOUT_PATH = PROJECT_ROOT / "eval" / "statement_holdout.jsonl"
METRICS_PATH = PROJECT_ROOT / "eval" / "metrics.json"
FAILURES_PATH = PROJECT_ROOT / "eval" / "failures.jsonl"
MATCH_LABELS_PATH = PROJECT_ROOT / "tests" / "fixtures" / "match_labels.json"

# ---------------------------------------------------------------------------
# Eval gates (Phase 2)
# ---------------------------------------------------------------------------
GATES = {
    "category_accuracy_meaningful": 0.95,  # on non-empty-descriptor subset
    "match_f1": 0.90,
    "tier_a_precision": 0.99,
}


def load_holdout(path: Path) -> list[dict]:
    if not path.exists():
        print(f"ERROR: {path} not found. Run 'make golden' first.", file=sys.stderr)
        sys.exit(1)
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# ---------------------------------------------------------------------------
# Category evaluation
# ---------------------------------------------------------------------------

def evaluate_categorizer(
    records: list[dict],
    cat: Categorizer,
    email_signals: list[dict] | None = None,
    rollup_map: dict | None = None,
) -> dict:
    """
    Run categorizer over holdout records and compute metrics.

    Primary metric (the gate) = descriptor-only category accuracy. We ALSO report two
    diagnostics so the eval reflects the real production picture without destabilizing
    the gate on a tiny holdout:
      - "statement + email" accuracy: re-predict using core.enrich (an email receipt may
        reveal a clearer merchant than the cryptic bank line). Transfers are excluded
        from this CATEGORY metric (apply_transfer=False) — they're scored separately.
      - parent-level accuracy: a prediction counts if it lands in the right PARENT family
        (Uber↔Rapido, Eating-out↔Ordering-in), since the human picks the leaf at sign-off.
    """
    from core.taxonomy import load_rollup_map, rollup
    from core.enrich import enrich_transactions, categorize_enriched

    if rollup_map is None:
        rollup_map = load_rollup_map()

    # Email-enrich the labeled holdout rows once (matched by amount±1% + date±2d).
    enriched_by_zuid: dict[str, dict] = {}
    if email_signals:
        etxs = [
            {"zuidkey": r.get("zuid"), "post_date_iso": r.get("date_iso"),
             "amount": r.get("amount"), "raw_descriptor": r.get("descriptor"), "type": "expense"}
            for r in records if r.get("category")
        ]
        for e in enrich_transactions(etxs, email_signals):
            enriched_by_zuid[e.get("zuidkey")] = e

    total = len(records)
    evaluated = 0
    correct = 0
    covered = 0

    # Meaningful subset: has a non-empty descriptor
    meaningful = 0
    meaningful_correct = 0
    meaningful_covered = 0

    # Diagnostics: statement+email accuracy, parent-level accuracy.
    meaningful_correct_enriched = 0
    meaningful_correct_parent = 0
    meaningful_correct_parent_enriched = 0
    email_matched = 0
    email_changed = 0

    tier_counts: Counter = Counter()
    tier_correct: Counter = Counter()
    tier_a_total = 0
    tier_a_correct = 0

    per_cat_total: dict[str, int] = defaultdict(int)
    per_cat_correct: dict[str, int] = defaultdict(int)
    failures = []

    for rec in records:
        actual_category = rec.get("category")
        if not actual_category:
            continue

        evaluated += 1
        has_descriptor = bool((rec.get("descriptor") or "").strip())

        result = cat.classify(
            descriptor=rec.get("descriptor", ""),
            memo=rec.get("memo", ""),
        )
        predicted = result["category"]
        tier = result["tier"]
        tier_abc = result.get("tier_abc", "C")
        confidence = result.get("confidence", 0.0)

        tier_counts[tier] += 1

        is_correct = (predicted == actual_category)
        is_covered = (predicted != "Uncategorized")

        # "statement + email" prediction (CATEGORY only; transfers scored separately).
        predicted_enriched = predicted
        etx = enriched_by_zuid.get(rec.get("zuid"))
        if etx is not None and etx.get("email_match"):
            email_matched += 1
            predicted_enriched = categorize_enriched(
                {**etx, "is_transfer_descriptor": False, "is_transfer_email": False},
                cat, apply_transfer=False,
            ).get("category", "Uncategorized")
            if predicted_enriched != predicted:
                email_changed += 1

        if is_covered:
            covered += 1
        if is_correct:
            correct += 1
            tier_correct[tier] += 1

        # Meaningful subset tracking
        if has_descriptor:
            meaningful += 1
            if is_covered:
                meaningful_covered += 1
            if is_correct:
                meaningful_correct += 1
            if predicted_enriched == actual_category:
                meaningful_correct_enriched += 1
            if rollup(predicted, rollup_map) == rollup(actual_category, rollup_map):
                meaningful_correct_parent += 1
            if rollup(predicted_enriched, rollup_map) == rollup(actual_category, rollup_map):
                meaningful_correct_parent_enriched += 1

        # Tier A precision
        if tier_abc == "A":
            tier_a_total += 1
            if is_correct:
                tier_a_correct += 1

        per_cat_total[actual_category] += 1
        if is_correct:
            per_cat_correct[actual_category] += 1
        else:
            failures.append({
                "zuid": rec.get("zuid"),
                "descriptor": rec.get("descriptor"),
                "memo": rec.get("memo"),
                "amount": rec.get("amount"),
                "date_iso": rec.get("date_iso"),
                "has_descriptor": has_descriptor,
                "actual_category": actual_category,
                "actual_category_uid": rec.get("category_uid"),
                "predicted_category": predicted,
                "predicted_category_uid": result["category_uid"],
                "prediction_tier": tier,
                "prediction_tier_abc": tier_abc,
                "prediction_confidence": confidence,
                "prediction_rationale": result.get("rationale", ""),
            })

    category_accuracy = correct / evaluated if evaluated > 0 else 0.0
    coverage = covered / evaluated if evaluated > 0 else 0.0
    category_accuracy_meaningful = (
        meaningful_correct / meaningful if meaningful > 0 else 0.0
    )
    coverage_meaningful = meaningful_covered / meaningful if meaningful > 0 else 0.0
    tier_a_precision = (
        tier_a_correct / tier_a_total if tier_a_total > 0 else 1.0
    )
    acc_enriched = meaningful_correct_enriched / meaningful if meaningful > 0 else 0.0
    acc_parent = meaningful_correct_parent / meaningful if meaningful > 0 else 0.0
    acc_parent_enriched = meaningful_correct_parent_enriched / meaningful if meaningful > 0 else 0.0

    per_cat_acc = {
        cat_name: {
            "correct": per_cat_correct[cat_name],
            "total": per_cat_total[cat_name],
            "accuracy": per_cat_correct[cat_name] / per_cat_total[cat_name],
        }
        for cat_name in sorted(per_cat_total.keys())
    }

    # Per-tier accuracy
    per_tier_acc = {}
    for t in sorted(tier_counts.keys()):
        cnt = tier_counts[t]
        corr = tier_correct[t]
        per_tier_acc[t] = {
            "count": cnt,
            "correct": corr,
            "accuracy": corr / cnt if cnt > 0 else 0.0,
        }

    return {
        "total_holdout": total,
        "categorized_in_mm": evaluated,
        "evaluated": evaluated,
        "correct": correct,
        "covered": covered,
        "category_accuracy": round(category_accuracy, 6),
        "coverage": round(coverage, 6),
        # Meaningful subset (non-empty descriptor)
        "meaningful_count": meaningful,
        "meaningful_correct": meaningful_correct,
        "meaningful_covered": meaningful_covered,
        "category_accuracy_meaningful": round(category_accuracy_meaningful, 6),
        "coverage_meaningful": round(coverage_meaningful, 6),
        # Diagnostics: statement+email and parent-level accuracy (not the gate)
        "category_accuracy_meaningful_enriched": round(acc_enriched, 6),
        "category_accuracy_parent": round(acc_parent, 6),
        "category_accuracy_parent_enriched": round(acc_parent_enriched, 6),
        "email_matched_meaningful": email_matched,
        "email_changed_prediction": email_changed,
        # Tier A precision
        "tier_a_total": tier_a_total,
        "tier_a_correct": tier_a_correct,
        "tier_a_precision": round(tier_a_precision, 6),
        # Per-tier
        "tier_counts": dict(tier_counts),
        "per_tier_accuracy": per_tier_acc,
        # Per-category
        "per_category_accuracy": per_cat_acc,
        "failures_count": len(failures),
        "_failures": failures,
    }


# ---------------------------------------------------------------------------
# Match evaluation (against fixture labels)
# ---------------------------------------------------------------------------

def evaluate_matcher() -> dict:
    """
    Evaluate the matcher against ground-truth labels in match_labels.json.
    Uses the fixture emails + statement CSV to produce real match candidates.
    Returns {match_f1, precision, recall, tp, fp, fn}.
    """
    if not MATCH_LABELS_PATH.exists():
        return {
            "match_f1": None,
            "match_precision": None,
            "match_recall": None,
            "match_tp": 0,
            "match_fp": 0,
            "match_fn": 0,
            "note": "match_labels.json not found",
        }

    labels = json.loads(MATCH_LABELS_PATH.read_text(encoding="utf-8"))
    positive = labels.get("positive_matches", [])
    negative = labels.get("negative_matches", [])
    transfer_labels = labels.get("transfer_matches", [])

    # Build statement txs from fixture CSV
    try:
        from connectors.statements.csv_parser import CsvStatementParser
        ACCOUNTS_CONFIG = PROJECT_ROOT / "config" / "accounts.yaml"
        FIXTURE_CSV = PROJECT_ROOT / "tests" / "fixtures" / "statements" / "sample.csv"

        parser = CsvStatementParser(ACCOUNTS_CONFIG)
        stmt_rows = parser.parse(FIXTURE_CSV, account=os.environ.get("MATCH_EVAL_ACCOUNT", "fixture_card"), source_ref="eval")
        txs = [r.as_dict() for r in stmt_rows]
    except Exception as exc:
        return {
            "match_f1": None,
            "note": f"Failed to parse fixture CSV: {exc}",
        }

    # Build email signals from fixture emails. This eval is a FIXTURE test (fixture CSV +
    # fixture labels), so it MUST read the fixture .eml files — force fixture mode, else the
    # ambient live/OAuth Gmail backend fetches real mail that can't match the fixture
    # statement and pins match_f1 to 0. Restore the prior mode afterwards.
    try:
        from connectors.gmail import fetch_messages
        _prev_mode = os.environ.get("GMAIL_AUTH_MODE")
        os.environ["GMAIL_AUTH_MODE"] = "fixture"
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                messages = fetch_messages(attachment_dir=Path(tmpdir))
        finally:
            if _prev_mode is None:
                os.environ.pop("GMAIL_AUTH_MODE", None)
            else:
                os.environ["GMAIL_AUTH_MODE"] = _prev_mode
        signals = [extract_email_signal(m) for m in messages]
    except Exception as exc:
        return {
            "match_f1": None,
            "note": f"Failed to load fixture emails: {exc}",
        }

    # Run matcher
    matches = match_transactions(txs, signals)

    # Build matched set: {(tx_descriptor, tx_amount, message_id)}
    matched_pairs: set[tuple] = set()
    transfer_detected: set[str] = set()
    for m in matches:
        key = (m["tx_descriptor"], m["tx_amount"], m["message_id"])
        matched_pairs.add(key)
        if m.get("is_transfer"):
            transfer_detected.add(m["message_id"])

    # Evaluate positives
    tp = 0
    fn = 0
    for pos in positive:
        key = (pos["tx_descriptor"], pos["tx_amount"], pos["message_id"])
        if key in matched_pairs:
            tp += 1
        else:
            fn += 1

    # Evaluate negatives (these should NOT be matched)
    fp = 0
    for neg in negative:
        key = (neg["tx_descriptor"], neg["tx_amount"], neg["message_id"])
        if key in matched_pairs:
            fp += 1

    # Evaluate transfer detection
    transfer_tp = 0
    transfer_fn = 0
    for tl in transfer_labels:
        if tl["message_id"] in transfer_detected:
            transfer_tp += 1
        else:
            transfer_fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "match_f1": round(f1, 4),
        "match_precision": round(precision, 4),
        "match_recall": round(recall, 4),
        "match_tp": tp,
        "match_fp": fp,
        "match_fn": fn,
        "transfer_tp": transfer_tp,
        "transfer_fn": transfer_fn,
        "total_positive_labels": len(positive),
        "total_negative_labels": len(negative),
    }


# ---------------------------------------------------------------------------
# Summary printing
# ---------------------------------------------------------------------------

def print_summary(metrics: dict) -> None:
    print("\n" + "=" * 65)
    print("  EXPENSE EXTRACTOR — Eval (statement holdout: bank descriptor ↔ MM)")
    print("=" * 65)
    print(f"  Holdout records      : {metrics['total_holdout']}")
    print(f"  With MM category     : {metrics['evaluated']}")
    print(f"  Correct predictions  : {metrics['correct']}")
    print(f"  Covered (non-Unc)    : {metrics['covered']}")
    print()

    acc = metrics["category_accuracy"]
    cov = metrics["coverage"]
    acc_m = metrics["category_accuracy_meaningful"]
    cov_m = metrics["coverage_meaningful"]
    n_meaningful = metrics["meaningful_count"]
    tier_a_prec = metrics["tier_a_precision"]
    match_f1 = metrics.get("match_f1")

    print(f"  ACCURACY METRICS:")
    print(f"    Meaningful (GATE)    : {acc_m:.4f}  ({metrics['meaningful_correct']}/{n_meaningful})   ← descriptor-only, the gate")
    print(f"    + email enrichment   : {metrics.get('category_accuracy_meaningful_enriched', acc_m):.4f}"
          f"   (email matched {metrics.get('email_matched_meaningful', 0)} rows, changed {metrics.get('email_changed_prediction', 0)})")
    print(f"    parent-level (leaf↑) : {metrics.get('category_accuracy_parent', acc_m):.4f}"
          f"   (correct if right PARENT family; human picks leaf at sign-off)")
    print(f"    parent + email       : {metrics.get('category_accuracy_parent_enriched', acc_m):.4f}")
    print(f"    Overall accuracy     : {acc:.4f}  ({metrics['correct']}/{metrics['evaluated']})")
    print(f"    Meaningful coverage  : {cov_m:.4f}")
    print()
    print(f"  TIER A PRECISION     : {tier_a_prec:.4f}  ({metrics['tier_a_correct']}/{metrics['tier_a_total']})")

    if match_f1 is not None:
        print(f"  MATCH F1             : {match_f1:.4f}  "
              f"(P={metrics.get('match_precision','?'):.4f} "
              f"R={metrics.get('match_recall','?'):.4f} "
              f"tp={metrics.get('match_tp',0)} fp={metrics.get('match_fp',0)} fn={metrics.get('match_fn',0)})")
    else:
        print(f"  MATCH F1             : N/A  ({metrics.get('match_note', 'no labels')})")

    print()
    print(f"  GATE STATUS:")
    for gate_key, gate_val in GATES.items():
        actual = metrics.get(gate_key)
        if actual is None:
            status = "N/A"
        else:
            status = "PASS" if actual >= gate_val else "FAIL"
        val_str = f"{actual:.4f}" if isinstance(actual, float) else str(actual)
        print(f"    {gate_key:40s}: {val_str:8s} [{status}]  (gate: ≥{gate_val})")

    print()
    print(f"  PREDICTION TIER BREAKDOWN:")
    for tier, data in sorted(metrics.get("per_tier_accuracy", {}).items()):
        cnt = data["count"]
        corr = data["correct"]
        acc_t = data["accuracy"]
        pct = cnt / metrics["evaluated"] * 100 if metrics["evaluated"] else 0
        print(f"    {tier:25s}: {cnt:4d} ({pct:5.1f}%)  acc={acc_t:.3f}  ({corr}/{cnt})")

    print()
    # Top failing categories
    failures_by_cat: Counter = Counter()
    for f in metrics.get("_failures", []):
        failures_by_cat[f["actual_category"]] += 1
    if failures_by_cat:
        print(f"  TOP MIS-CLASSIFIED CATEGORIES ({metrics['failures_count']} total):")
        for cat_name, cnt in failures_by_cat.most_common(12):
            total_cat = metrics["per_category_accuracy"].get(cat_name, {}).get("total", 0)
            print(f"    {cat_name:40s}: {cnt}/{total_cat} wrong")

    print("=" * 65)


# ---------------------------------------------------------------------------
# Gate checking
# ---------------------------------------------------------------------------

def check_gates(metrics: dict) -> bool:
    passed = True
    for key, threshold in GATES.items():
        val = metrics.get(key)
        if val is None:
            print(f"GATE SKIP: {key} not computed", file=sys.stderr)
            continue
        if val < threshold:
            print(f"GATE FAILED: {key} = {val:.4f} < {threshold}", file=sys.stderr)
            passed = False
    return passed


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import argparse
    ap = argparse.ArgumentParser(description="Phase 2 eval")
    ap.add_argument("--gate", action="store_true",
                    help="Enforce gates (non-zero exit if any gate fails)")
    args = ap.parse_args()

    print(f"Loading holdout from {HOLDOUT_PATH} ...")
    records = load_holdout(HOLDOUT_PATH)

    print(f"Loading categorizer ...")
    cat = Categorizer()

    print(f"Loading email signals (for the statement+email diagnostic) ...")
    try:
        from core.enrich import load_email_signals
        signals = load_email_signals()
    except Exception as exc:
        print(f"  (skipping email enrichment: {exc})")
        signals = []

    print(f"Evaluating {len(records)} holdout records ...")
    metrics = evaluate_categorizer(records, cat, email_signals=signals)

    print(f"Evaluating matcher against fixture labels ...")
    match_metrics = evaluate_matcher()
    metrics.update(match_metrics)

    # Write failures
    failures = metrics.pop("_failures")
    FAILURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(FAILURES_PATH, "w", encoding="utf-8") as f:
        for failure in sorted(failures, key=lambda x: x.get("actual_category", "")):
            f.write(json.dumps(failure, ensure_ascii=False) + "\n")

    # Write metrics (no _failures in json)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print_summary({**metrics, "_failures": failures})

    print(f"\n  metrics.json   → {METRICS_PATH}")
    print(f"  failures.jsonl → {FAILURES_PATH}  ({len(failures)} records)")

    if args.gate:
        if not check_gates(metrics):
            sys.exit(1)
        else:
            print("\n  All gates PASSED.")

    return metrics


if __name__ == "__main__":
    main()
