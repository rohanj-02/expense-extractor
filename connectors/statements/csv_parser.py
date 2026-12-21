"""
connectors/statements/csv_parser.py — Generic CSV statement parser.

Driven by per-account column-mapping in config/accounts.yaml under:

  accounts:
    - uid: "..."
      csv_column_map:
        date:        "Date"          # column header for posting date
        amount:      "Amount"        # debit/credit combined or debit-only column
        debit:       "Debit"         # (alternative) debit-only column
        credit:      "Credit"        # (alternative) credit-only column
        description: "Description"   # narration / description column
        balance:     "Balance"       # (optional)
        date_format: "%d/%m/%Y"      # strptime format string
        currency:    "INR"           # default currency
        encoding:    "utf-8"         # file encoding (default utf-8)
        skip_rows:   0               # rows to skip after the header

If 'amount' is present: positive = credit/income, negative = debit/expense.
If 'debit'/'credit' columns are present: debit rows = expense, credit rows = income.

See tests/fixtures/statements/sample.csv for the expected format.
"""

from __future__ import annotations

import csv
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Optional

import yaml

from connectors.statements.base import StatementParser, StatementTx

PROJECT_ROOT = Path(__file__).parent.parent.parent
ACCOUNTS_CONFIG = PROJECT_ROOT / "config" / "accounts.yaml"


def _load_account_map(accounts_config: Path = ACCOUNTS_CONFIG) -> dict:
    """Return uid → account dict from accounts.yaml."""
    with open(accounts_config, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return {a["uid"]: a for a in data.get("accounts", [])}


def _parse_amount(raw: str) -> Optional[float]:
    """Parse an amount string like '1,234.56' or '-500' → float, or None if blank."""
    cleaned = raw.strip().replace(",", "").replace("₹", "").replace("Rs.", "").replace("INR", "").strip()
    if not cleaned or cleaned in {"-", "—", "N/A"}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_date(raw: str, fmt: str) -> str:
    """Parse a date string with the given strptime format → ISO YYYY-MM-DD."""
    raw = raw.strip()
    try:
        return datetime.strptime(raw, fmt).date().isoformat()
    except ValueError:
        # Try a few common fallbacks
        for fallback in ("%Y-%m-%d", "%d-%m-%Y", "%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d"):
            try:
                return datetime.strptime(raw, fallback).date().isoformat()
            except ValueError:
                continue
        raise ValueError(f"Cannot parse date {raw!r} with format {fmt!r}")


class CsvStatementParser(StatementParser):
    """
    CSV statement parser driven by the account's csv_column_map in accounts.yaml.
    """

    def __init__(self, accounts_config: Path = ACCOUNTS_CONFIG):
        self._account_map = _load_account_map(accounts_config)

    def can_parse(self, file_path: Path) -> bool:
        return file_path.suffix.lower() == ".csv"

    def parse(
        self,
        file_path: Path,
        account: str,
        source_ref: str,
    ) -> list[StatementTx]:
        """
        Parse a CSV statement for the given account uid.

        Looks up the csv_column_map from accounts.yaml.
        If the account has no csv_column_map, raises ValueError.
        """
        acct = self._account_map.get(account)
        if acct is None:
            raise ValueError(f"Unknown account uid {account!r}")

        col_map = acct.get("csv_column_map")
        if col_map is None:
            raise ValueError(
                f"Account {account!r} ({acct.get('name', '')}) has no csv_column_map in accounts.yaml"
            )

        date_col = col_map.get("date", "Date")
        desc_col = col_map.get("description", "Description")
        amount_col = col_map.get("amount")
        debit_col = col_map.get("debit")
        credit_col = col_map.get("credit")
        balance_col = col_map.get("balance")
        date_fmt = col_map.get("date_format", "%d/%m/%Y")
        currency = col_map.get("currency", "INR")
        encoding = col_map.get("encoding", "utf-8")
        skip_rows = int(col_map.get("skip_rows", 0))

        rows: list[StatementTx] = []

        with open(file_path, encoding=encoding, newline="") as f:
            # Skip extra header rows if requested
            for _ in range(skip_rows):
                next(f)
            reader = csv.DictReader(f)
            for row in reader:
                # Strip whitespace from all keys and values
                row = {k.strip(): (v.strip() if v else "") for k, v in row.items() if k}

                # Date
                raw_date = row.get(date_col, "").strip()
                if not raw_date:
                    continue  # skip blank rows
                try:
                    post_date = _parse_date(raw_date, date_fmt)
                except ValueError:
                    continue  # skip unparseable date rows

                # Descriptor
                raw_desc = row.get(desc_col, "").strip()

                # Amount / type
                if amount_col and amount_col in row:
                    amt = _parse_amount(row[amount_col])
                    if amt is None:
                        continue
                    if amt >= 0:
                        tx_type = "income"
                        amount = amt
                    else:
                        tx_type = "expense"
                        amount = abs(amt)
                elif debit_col and credit_col:
                    debit = _parse_amount(row.get(debit_col, ""))
                    credit = _parse_amount(row.get(credit_col, ""))
                    if debit and debit > 0:
                        tx_type = "expense"
                        amount = debit
                    elif credit and credit > 0:
                        tx_type = "income"
                        amount = credit
                    else:
                        continue  # both blank — skip
                else:
                    continue  # no usable amount column

                # Balance (optional)
                balance = None
                if balance_col and balance_col in row:
                    balance = _parse_amount(row[balance_col])

                tx = StatementTx(
                    account=account,
                    post_date_iso=post_date,
                    amount=amount,
                    currency=currency,
                    type=tx_type,
                    raw_descriptor=raw_desc,
                    source_ref=source_ref,
                    balance=balance,
                )
                rows.append(tx)

        self._assert_nonempty(rows, str(file_path))
        return rows
