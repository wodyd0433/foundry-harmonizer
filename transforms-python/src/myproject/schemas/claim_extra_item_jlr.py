"""JLR-specific extension of ClaimExtraItem schema.

Adds invoice_type and country columns to support:
  - SM multi-module false positive suppression in duplicate detection
  - Country-level analytics in ClaimGuard

invoice_type: "Quarterly" | "Sample Market" (from enriched Invoice_Type)
country:      Derived from market, e.g. "United Kingdom (GB)" → "United Kingdom"

The merged Claim Extra Item (c1700814) does NOT carry these columns;
they are available only on the JLR-specific dataset (31f5192f).
"""

import polars as pl
from transforms.api import Check
from transforms import expectations as E

from .claim_extra_item import ClaimExtraItem


class ClaimExtraItemJLR(ClaimExtraItem):
    """ClaimExtraItem schema extended with invoice_type and country for JLR."""

    SCHEMA = pl.Schema(
        {
            **dict(ClaimExtraItem.SCHEMA),
            "invoice_type": pl.Utf8,
            "country": pl.Utf8,
        }
    )

    invoice_type = "invoice_type"
    country = "country"

    @staticmethod
    def checks(prefix: str = "") -> list[Check]:
        label = f"{prefix} - " if prefix else ""
        return [
            Check(E.primary_key(ClaimExtraItem.claim_extra_item_pk), f"{label}Primary key", on_error="FAIL"),
            Check(E.schema().equals(ClaimExtraItemJLR.SCHEMA), f"{label}Schema", on_error="FAIL"),
            Check(E.col(ClaimExtraItem.extra_code).non_null(), f"{label}extra_code not null", on_error="FAIL"),
        ]
