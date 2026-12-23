"""
demo/benchmark.py — A SYNTHETIC benchmark for the agent: a labelled train set, a labelled test
set and a mailbox, all invented.

It shows what the agent is for, on data anyone can read. It is not evidence about real
expenses: whoever writes the data also decides how hard it is. Here every hard row but three
has something in the mailbox or the history that explains it, which real life does not promise.
Real-data scores are reported separately, in the README.

  demo/benchmark/train.jsonl    January to May: the labelled history the categorizer learns from
  demo/benchmark/test.jsonl     June: 100 labelled rows, never shown to the categorizer or agent with
                                their labels. `kind` says what each row tests:
      familiar    (70)  a merchant from the history on a new statement line
      receipt     (10)  a new merchant under its legal name; an email shows what was bought
      mixed       (11)  a marketplace filed in different ways before; the receipt decides
      renamed      (6)  a known payee under a different name; past expenses explain it
      no evidence  (3)  nothing explains it; the right behaviour is to say so
  demo/benchmark/emails.jsonl   receipts for the rows above, plus alerts and offers that explain nothing

    python -m demo.benchmark                 # rewrite the three files (same bytes every time)
    python -m demo.benchmark --score         # score with the recorded model turns
    python -m demo.benchmark --score --live  # score with the local model, and record its turns
    ... --first                              # agent-first: only KEYWORD_RULES run before the agent

Scoring runs eval/run_agent_eval.py, the same code that scores real data, in a throwaway folder.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "demo" / "benchmark"
REPLAY = DATA / "agent_replay.json"
REPLAY_FIRST = DATA / "agent_first_replay.json"
# What a person might write on day one: words for a kind of shop, no merchant names. For --first.
KEYWORD_RULES = {"Eating out": "cafe|restaurant|diner", "Supermarket": "mart|supermarket|grocery", "Metro": "metro",
                 "Fuel": "fuels?|petrol", "Pharmacy": "pharmacy|chemist", "Movies": "cinemas?|theatre", "Rent": "rent",
                 "Electricity": "electricity|power", "Hotels": "hotel|resort", "Trains": "rail|railway"}
SEED, YEAR = 11, 2026

# parent -> leaf -> [(merchant on the statement line, typical amount)]. All invented.
FAMILIAR: dict[str, dict[str, list[tuple[str, float]]]] = {
    "Food": {"Eating out": [("TANDOOR TALES", 640), ("CAFE MERIDIAN", 380), ("NOODLE NEST", 450)],
             "Ordering in": [("TIFFINLY", 420)]},
    "Groceries": {"Quick commerce": [("FRESHKART", 760)], "Supermarket": [("GREENLEAF MART", 2100)]},
    "Transport": {"Cab": [("ZIPRIDE", 260)], "Metro": [("CITY METRO CARD", 500)], "Fuel": [("HIGHWAY FUELS", 2400)]},
    "Shopping": {"Clothes": [("THREADHOUSE", 1800)]},
    "Bills": {"Phone": [("SKYTEL", 599)], "Internet": [("FIBERNEST", 999)], "Electricity": [("POWERGRID UTILITY", 1800)]},
    "Entertainment": {"Streaming": [("STREAMFLIX", 649)], "Movies": [("CINEMAX PLAZA", 700)]},
    "Health": {"Pharmacy": [("CAREPLUS PHARMACY", 420)]},
}
PLACES = ["LAKEVIEW", "HILLSIDE", "OLDTOWN", "RIVERSIDE", "NORTHGATE"]
PREFIXES = ["POS", "ECOM", "CARD"]

# Leaves that appear only through a handful of past expenses.
SPARSE = {"Books": ("Shopping", ["PAGETURNERS BOOKSHOP", "READERS CORNER"]),
          "Electronics": ("Shopping", ["VOLTBOX STORE", "GADGET GALLERY"]),
          "Home goods": ("Shopping", ["OAK AND LINEN", "KITCHEN CRAFTERS"]),
          "Pets": ("Family", ["PAWS VET CLINIC", "HAPPY TAILS GROOMING"]),
          "Courses": ("Education", ["SKILLFORGE ACADEMY", "LANGUAGE LOFT"]),
          "Hotels": ("Travel", ["SEABREEZE HOTEL", "HILLTOP INN"]),
          "Trains": ("Travel", ["RAILWAY TICKET COUNTER", "INTERCITY RAIL"]),
          "Gifts": ("Family", ["BLOOM FLORISTS", "GIFT EMPORIUM"])}

# (line, category, sender, subject, body around the amount, days the email is before the charge, amount)
RECEIPTS = [
    ("ECOM NIMBUS RETAIL LLP 4410", "Pets", "TailTown <orders@tailtown.example>", "Your TailTown order is on its way",
     "Items:\n  Grain-free dog food 5 kg x1\n  Chew toy x2\nOrder total: ₹{a}", 1, 2349.0),
    ("ECOM QV DIGITAL SERVICES 9031", "Courses", "Lernwerk <billing@lernwerk.example>", "Payment receipt: Statistics from scratch",
     "Thank you for enrolling in the 8-week online course Statistics from scratch.\nAmount paid: ₹{a}", 0, 3499.0),
    ("CARD ASHWOOD HOSPITALITY PVT 118", "Hotels", "Stay Ashwood <stay@ashwood.example>", "Booking confirmed: 2 nights",
     "Deluxe room, 2 nights, check-in 12 June.\nCharged to your card: ₹{a}", 2, 7820.0),
    ("ECOM TRKBK SOLUTIONS 5527", "Trains", "TrackBook <tickets@trackbook.example>", "E-ticket: Lakeview to Northgate",
     "Your train ticket is attached. Coach B2, seat 41.\nFare paid: ₹{a}", 1, 1265.0),
    ("POS MERIDIAN AGENCIES 7743", "Books", "Inkwell <hello@inkwell.example>", "Receipt from Inkwell",
     "2 x paperback novel\n1 x atlas\nTotal: ₹{a}", 0, 1140.0),
    ("ECOM BRIGHTWAY IMPEX 3018", "Electronics", "Ampere <orders@ampere.example>", "Order shipped",
     "Items:\n  Noise-cancelling headphones x1\nOrder total: ₹{a}", 2, 6799.0),
    ("CARD SOLACE ENTERPRISES 6605", "Gifts", "Petal Post <care@petalpost.example>", "Delivered to your friend",
     "Birthday bouquet with a gift card, delivered today.\nAmount: ₹{a}", 0, 1575.0),
    ("ECOM HLM TRADING CO 2290", "Home goods", "Nestwell <orders@nestwell.example>", "Order confirmed",
     "Items:\n  Cotton bedsheet set x1\n  Table lamp x1\nOrder total: ₹{a}", 3, 2890.0),
    ("ECOM OMNIPAY MERCHANT 8154", "Clothes", "Loom Lane <orders@loomlane.example>", "Your parcel is packed",
     "Items:\n  Linen shirt x2\nTotal paid: ₹{a}", 1, 2198.0),
    ("CARD VERDANT CONCEPTS 1172", "Pharmacy", "MediDrop <orders@medidrop.example>", "Prescription order delivered",
     "Items:\n  Antihistamine tablets x2\n  Digital thermometer x1\nBill amount: ₹{a}", 0, 846.0),
]

# Marketplaces: the same name on the line, filed by what was bought.
MIXED = {
    "SHOPSPHERE": ("ShopSphere <orders@shopsphere.example>", {
        "Electronics": ["USB-C charger x1", "Bluetooth speaker x1", "Wireless mouse x1", "Power bank x1"],
        "Home goods": ["Desk lamp x1", "Steel saucepan x1", "Bath towels x4", "Curtain rod x1"],
        "Books": ["Paperback mystery novel x1", "World history hardcover x1", "Crossword book x3"]}),
    "QUICKBITE": ("QuickBite <receipts@quickbite.example>", {
        "Ordering in": ["Paneer curry x1, Garlic naan x3", "Veg thali x2", "Margherita pizza x1"],
        "Quick commerce": ["Milk 1 l x2, Eggs x12", "Onions 1 kg x1, Rice 5 kg x1", "Washing powder x1, Bananas x6"]}),
}
# The owner's own notes on those past purchases. As in real data (core/statement_golden.py), a purchase
# is in the history twice: as the bank's line and as the note typed into the expense app.
NOTES = {
    ("SHOPSPHERE", "Electronics"): ["phone case and cable", "webcam", "earphones", "keyboard", "memory card"],
    ("SHOPSPHERE", "Home goods"): ["bedside lamp", "frying pan", "cushion covers", "doormat", "storage boxes"],
    ("SHOPSPHERE", "Books"): ["cookbook", "novel for the trip", "atlas for school", "puzzle book", "biography"],
    ("QUICKBITE", "Ordering in"): ["biryani dinner", "dosa breakfast", "pizza night", "noodles", "thali lunch"],
    ("QUICKBITE", "Quick commerce"): ["milk and bread", "vegetables", "dish soap and rice", "fruit and curd", "eggs, tomatoes"],
}
MIXED_TEST = [("SHOPSPHERE", c) for c in ("Electronics", "Home goods", "Books", "Books", "Home goods", "Electronics")] + \
             [("QUICKBITE", c) for c in ("Quick commerce", "Ordering in", "Quick commerce", "Ordering in", "Quick commerce")]

# A payee the history knows by another name: (past line, parent, category, amount, new line)
RENAMED = [
    ("NEFT RENT MENON FLAT 4B", "Home", "Rent", 18500.0, "IMPS 4412 MENON R HOUSING"),
    ("CARD KORAL FITNESS CLUB", "Health", "Gym", 1499.0, "AUTOPAY KORALFIT 8812"),
    ("NEFT SITA PIANO LESSONS", "Education", "Music lessons", 2400.0, "IMPS 7718 SITA K"),
    ("CARD SAFEHARBOR INSURANCE CO", "Bills", "Insurance", 3120.0, "ACH SAFEHARBORINS 20931"),
    ("CARD BLUE LAUNDRY SERVICE", "Home", "Laundry", 640.0, "POS BLUELAUNDRYSVC 77"),
    ("NEFT LITTLE OAKS DAYCARE", "Family", "Childcare", 9800.0, "ACH LITTLEOAKS FEES 3307"),
]
NO_EVIDENCE = [("NEFT OUTWARD 5512", "Gifts", 2750.0), ("CARD MISC CHARGE 0091", "Hotels", 1980.0),
               ("IMPS TRF 6640", "Laundry", 915.0)]


def _uid(name: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"synthetic-agent-benchmark/{name}")).upper()


def build() -> dict[str, list[dict]]:
    """The whole benchmark, from a fixed seed."""
    rng = random.Random(SEED)
    parent = {leaf: p for p, leaves in FAMILIAR.items() for leaf in leaves}
    parent.update({leaf: p for leaf, (p, _) in SPARSE.items()})
    parent.update({c: p for _, p, c, *_ in RENAMED})
    train, test, emails = [], [], []

    def row(out: list, desc: str, cat: str, amount: float, day: date, **extra) -> dict:
        out.append({"zuid": _uid(f"{'test' if out is test else 'train'}/{len(out)}"), "descriptor": desc, "memo": "",
                    "amount": round(float(amount), 2), "currency": "INR", "date_iso": day.isoformat(),
                    "account_uid": _uid("account"), "type": "1", "type_name": "expense", "category": cat,
                    "category_uid": _uid(f"category/{cat}"), "category_parent": parent[cat], **extra})
        return out[-1]

    def mail(frm: str, subject: str, body: str, day: date) -> None:
        emails.append({"message_id": f"<bench-{len(emails) + 1}@synthetic.example>", "from_addr": frm, "subject": subject,
                       "date_iso": day.isoformat(), "body_text": body + "\n"})

    past = lambda: date(YEAR, 1, 1) + timedelta(days=rng.randint(0, 150))  # noqa: E731
    june = lambda: date(YEAR, 6, rng.randint(5, 28))  # noqa: E731
    line = lambda m: f"{rng.choice(PREFIXES)} {m} {rng.choice(PLACES)} {rng.randint(100, 9999)}"  # noqa: E731
    money = lambda a: round(a * rng.uniform(0.6, 1.4), 2)  # noqa: E731

    # --- train: January to May ---
    familiar = [(m, a, leaf) for leaves in FAMILIAR.values() for leaf, ms in leaves.items() for m, a in ms]
    for m, a, leaf in familiar:
        for _ in range(rng.randint(8, 14)):
            row(train, line(m), leaf, money(a), past())
    for leaf, (_, merchants) in SPARSE.items():
        for m in merchants:
            for _ in range(3):
                row(train, line(m), leaf, money(1900), past())
    for m, (_, kinds) in MIXED.items():
        for leaf in kinds:
            for note in NOTES[m, leaf]:
                bank = row(train, line(m), leaf, money(900), past())
                train.append({**bank, "descriptor": f"{m.title()} {note}"})
    for desc, _, cat, amount, _ in RENAMED:
        for month in range(1, 6):
            row(train, desc, cat, amount, date(YEAR, month, 3))

    # --- test: June ---
    for i in range(70):
        m, a, leaf = familiar[i % len(familiar)]
        row(test, line(m), leaf, money(a), june(), kind="familiar")
    for desc, cat, frm, subject, body, before, amount in RECEIPTS:
        d = june()
        row(test, desc, cat, amount, d, kind="receipt")
        mail(frm, subject, body.format(a=f"{amount:,.2f}"), d - timedelta(days=before))
    used: Counter = Counter()
    for m, cat in MIXED_TEST:
        frm, kinds = MIXED[m]
        d, amount = june(), money(900)
        row(test, line(m), cat, amount, d, kind="mixed")
        item = kinds[cat][used[m, cat] % len(kinds[cat])]
        used[m, cat] += 1
        mail(frm, "Order delivered", f"Items:\n  {item}\nOrder total: ₹{amount:,.2f}", d - timedelta(days=rng.randint(0, 2)))
    for _, _, cat, amount, desc in RENAMED:
        row(test, desc, cat, amount, date(YEAR, 6, 3), kind="renamed")
    for desc, cat, amount in NO_EVIDENCE:
        row(test, desc, cat, amount, june(), kind="no evidence")

    # --- mail that explains nothing: alerts for test rows, and offers with prices in them ---
    for r in rng.sample(test, 12):
        mail("Demo Bank Alerts <alerts@demobank.example>", "Card transaction alert",
             f"₹{r['amount']:,.2f} was charged to your card ending 0000. Not you? Call us.", date.fromisoformat(r["date_iso"]))
    for who in ("FreshKart", "ShopSphere", "Nestwell", "Ampere", "TailTown", "ThreadHouse"):
        mail(f"{who} <offers@{who.lower()}.example>", "This week's offers", f"Deals from ₹{rng.randint(1, 20) * 100 - 1:,.2f}. "
             "Ends Sunday.", june())
    test.sort(key=lambda r: (r["date_iso"], r["descriptor"]))
    emails.sort(key=lambda e: (e["date_iso"], e["message_id"]))
    return {"train": train, "test": test, "emails": emails}


def write(folder: Path = DATA) -> dict[str, int]:
    folder.mkdir(parents=True, exist_ok=True)
    data = build()
    for name, rows in data.items():
        (folder / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return {k: len(v) for k, v in data.items()}


def _read(name: str) -> list[dict]:
    return [json.loads(x) for x in (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


def score(live: bool = False, first: bool = False) -> dict:
    """Score the test set with and without the agent. Returns the summary shown in the demo.
    `first`: "without" is then KEYWORD_RULES alone, and the agent does everything they do not place."""
    from eval.run_agent_eval import summarize
    replay = REPLAY_FIRST if first else REPLAY
    with tempfile.TemporaryDirectory(prefix="agent-benchmark-") as tmp:
        ws = Path(tmp)
        for d in ("core", "connectors"):
            shutil.copytree(REPO / d, ws / d, ignore=shutil.ignore_patterns("__pycache__"))
        for d in ("eval", "config", "data/golden", "data/raw/emails"):
            (ws / d).mkdir(parents=True)
        shutil.copy2(REPO / "eval" / "run_agent_eval.py", ws / "eval")
        for name in ("train", "statement_train", "combined_train"):
            shutil.copy2(DATA / "train.jsonl", ws / "data" / "golden" / f"{name}.jsonl")
        shutil.copy2(DATA / "test.jsonl", ws / "eval" / "statement_holdout.jsonl")
        for i, m in enumerate(_read("emails")):
            (ws / "data" / "raw" / "emails" / f"{i:03d}.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
        if first:
            rules = [{"id": leaf, "regex": rf"\b({words})\b", "category": leaf, "category_uid": _uid(f"category/{leaf}")}
                     for leaf, words in KEYWORD_RULES.items()]
            (ws / "config" / "rules.yaml").write_text(json.dumps({"version": 1, "rules": rules}), encoding="utf-8")   # JSON is YAML
        env = {**os.environ, "PYTHONPATH": str(ws), "EXPENSE_FIXTURE_MODE": "1", "AGENT_BACKEND": "ollama" if live else "replay",
               "AGENT_REPLAY": str(replay), "CATEGORIZER": "rules" if first else "full"}
        def sh(*args: str) -> None:
            res = subprocess.run([sys.executable, *args], cwd=ws, env=env, capture_output=True, text=True)
            if res.returncode:
                raise RuntimeError(f"{' '.join(args)} failed:\n{res.stdout[-1500:]}\n{res.stderr[-1500:]}")
        sh("-m", "core.memory")
        sh("-m", "core.merchant_memory")
        sh("eval/run_agent_eval.py", "--raw", "out.json", *(["--record", str(replay)] if live else []))
        results = json.loads((ws / "out.json").read_text(encoding="utf-8"))
    kinds = {r["zuid"]: r["kind"] for r in _read("test")}
    out = {"synthetic": True, "train_rows": len(_read("train")),
           **summarize(results, json.loads(replay.read_text(encoding="utf-8"))["model"])}
    out["by_kind"] = {k: {"rows": n, "right_before": sum(r["before"] == r["truth"] for r in results if kinds[r["zuid"]] == k),
                          "right_after": sum(r["after"] == r["truth"] for r in results if kinds[r["zuid"]] == k)}
                      for k, n in Counter(kinds.values()).most_common()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="The synthetic agent benchmark")
    ap.add_argument("--score", action="store_true", help="score it instead of writing it")
    ap.add_argument("--live", action="store_true", help="with --score: use the local model and record its turns")
    ap.add_argument("--first", action="store_true", help="with --score: agent-first, after a few keyword rules")
    args = ap.parse_args()
    print(json.dumps(score(args.live, args.first) if args.score else write(), indent=2))


if __name__ == "__main__":
    main()
