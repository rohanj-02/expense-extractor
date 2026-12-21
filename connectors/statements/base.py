"""
connectors/statements/base.py — Abstract base + canonical StatementTx for statement parsers.

Each concrete parser (csv_parser.py, pdf_parser.py) subclasses StatementParser and
returns a list of StatementTx objects.

StatementTx is the canonical record for a single row from a bank statement:
  - account:         human-readable account label/name (display); for the fixture/CSV
                     path this is the account uid string from config/accounts.yaml
  - post_date_iso:   YYYY-MM-DD posting date
  - amount:          float, always positive (sign implied by type)
  - currency:        str (e.g. "INR")
  - type:            "expense" | "income" | "transfer_out" | "transfer_in"
  - raw_descriptor:  original description from the statement
  - source_ref:      sha1 of the source file (content-address)
  - account_uid:     ZASSETUID this row commits into (resolved from the statement);
                     None until the account is mapped (see core/accounts.py)

ZUIDs for statement transactions are generated deterministically (docs/design.md, Determinism):
  sha1(account_uid + post_date_iso + amount_str + normalized_descriptor)
falling back to `account` when account_uid is not set.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class StatementTx:
    """Canonical record for one row parsed from a bank statement."""

    account: str                  # Account uid from accounts.yaml
    post_date_iso: str            # YYYY-MM-DD
    amount: float                 # Always positive
    currency: str                 # e.g. "INR"
    type: str                     # "expense" | "income" | "transfer_out" | "transfer_in"
    raw_descriptor: str           # Original description from the statement
    source_ref: str               # sha1 of source file

    # Optional fields set by parsers / account resolution when available
    value_date_iso: Optional[str] = None
    balance: Optional[float] = None
    account_uid: Optional[str] = None   # ZASSETUID, resolved post-parse

    def zuidkey(self) -> str:
        """Generate a deterministic ZUIDID for this transaction (docs/design.md, Determinism)."""
        raw = (
            (self.account_uid or self.account)
            + self.post_date_iso
            + f"{self.amount:.2f}"
            + self.raw_descriptor.lower().strip()
        )
        return hashlib.sha1(raw.encode()).hexdigest()

    def as_dict(self) -> dict:
        return {
            "zuidkey": self.zuidkey(),
            "account": self.account,
            "account_uid": self.account_uid,
            "post_date_iso": self.post_date_iso,
            "amount": self.amount,
            "currency": self.currency,
            "type": self.type,
            "raw_descriptor": self.raw_descriptor,
            "source_ref": self.source_ref,
            "value_date_iso": self.value_date_iso,
            "balance": self.balance,
        }


class StatementParser(ABC):
    """
    Abstract base class for bank statement parsers.

    Subclasses must implement:
      can_parse(file_path) → bool
      parse(file_path, account, source_ref) → list[StatementTx]

    Parsers must assert:
      - At least one row was parsed (raises ValueError if not).
      - When a stated total is available, parsed sum reconciles within tolerance.
    """

    RECONCILE_TOLERANCE = 0.02  # 2 paise tolerance for float rounding

    @abstractmethod
    def can_parse(self, file_path: Path) -> bool:
        """Return True if this parser can handle the given file."""
        ...

    @abstractmethod
    def parse(
        self,
        file_path: Path,
        account: str,
        source_ref: str,
    ) -> list[StatementTx]:
        """
        Parse a statement file and return canonical StatementTx rows.

        Args:
            file_path:  Path to the statement file.
            account:    Account uid string from accounts.yaml.
            source_ref: sha1 of the file contents (content address).

        Raises:
            ValueError: if parsed row count == 0 or sum reconciliation fails.
        """
        ...

    def _assert_nonempty(self, rows: list[StatementTx], source: str) -> None:
        if not rows:
            raise ValueError(f"Statement parser produced 0 rows for {source!r}")

    def _assert_reconcile(
        self,
        rows: list[StatementTx],
        stated_total: float,
        source: str,
    ) -> None:
        parsed_total = sum(r.amount for r in rows)
        delta = abs(parsed_total - stated_total)
        if delta > self.RECONCILE_TOLERANCE:
            raise ValueError(
                f"Reconciliation failed for {source!r}: "
                f"parsed_sum={parsed_total:.2f}, stated_total={stated_total:.2f}, "
                f"delta={delta:.2f} > tolerance={self.RECONCILE_TOLERANCE}"
            )
