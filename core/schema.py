"""
core/schema.py — Canonical data types for Expense Extractor.

A Transaction record represents one de-duplicated, normalized entry from
any source (Money Manager history, bank statement, or email extraction).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# ZDO_TYPE constants
# ---------------------------------------------------------------------------
TYPE_INCOME = "0"
TYPE_EXPENSE = "1"
TYPE_TRANSFER_OUT = "3"
TYPE_TRANSFER_IN = "4"

ZDO_TYPE_MAP = {
    TYPE_INCOME: "income",
    TYPE_EXPENSE: "expense",
    TYPE_TRANSFER_OUT: "transfer_out",
    TYPE_TRANSFER_IN: "transfer_in",
}

CORE_DATA_EPOCH_OFFSET = 978307200  # seconds: 2001-01-01 → 1970-01-01


# ---------------------------------------------------------------------------
# Transaction — the canonical record flowing through every pipeline stage
# ---------------------------------------------------------------------------
@dataclass
class Transaction:
    # Identity
    zuid: str                       # Stable dedup key (from ZINOUTCOME.ZUID)

    # What
    descriptor: str                 # ZCONTENT (primary description / merchant)
    memo: str                       # ZMEMO (secondary note)
    amount: float                   # ZAMOUNT (always positive; sign implied by type)
    currency: str                   # ZCURRENCY (e.g. "INR")

    # When
    date_iso: str                   # ISO 8601 date, e.g. "2024-03-15"

    # Who (account)
    account_uid: str                # ZASSETUID
    account_name: str               # Resolved from ZASSET

    # Classification
    type: str                       # ZDO_TYPE raw value ("0","1","3","4")
    type_name: str                  # Human label from ZDO_TYPE_MAP

    category_uid: Optional[str]     # ZCATEGORYUID → ZCATEGORY.ZUID
    category: Optional[str]         # Leaf category name (ZCATEGORY.ZNAME)
    category_parent: Optional[str]  # Parent category name (via ZPUID join)

    # Pipeline annotations (set by later stages)
    predicted_category: Optional[str] = None
    predicted_category_uid: Optional[str] = None
    prediction_tier: Optional[str] = None   # "memory", "embedding", "llm", "rule"
    prediction_confidence: Optional[float] = None

    def as_dict(self) -> dict:
        return {
            "zuid": self.zuid,
            "descriptor": self.descriptor,
            "memo": self.memo,
            "amount": self.amount,
            "currency": self.currency,
            "date_iso": self.date_iso,
            "account_uid": self.account_uid,
            "account_name": self.account_name,
            "type": self.type,
            "type_name": self.type_name,
            "category_uid": self.category_uid,
            "category": self.category,
            "category_parent": self.category_parent,
            "predicted_category": self.predicted_category,
            "predicted_category_uid": self.predicted_category_uid,
            "prediction_tier": self.prediction_tier,
            "prediction_confidence": self.prediction_confidence,
        }
