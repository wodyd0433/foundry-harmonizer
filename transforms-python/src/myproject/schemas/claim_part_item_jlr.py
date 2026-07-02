"""JLR-specific extension of ClaimPartItem schema.

Adds invoice_type and country columns to support:
  - SM multi-module false positive suppression in duplicate detection
  - Country-level analytics in ClaimGuard

invoice_type: "Quarterly" | "Sample Market" (from enriched Invoice_Type)
country:      Derived from market, e.g. "United Kingdom (GB)" → "United Kingdom"

The merged Claim Part Item (cc97ce1a) does NOT carry these columns;
they are available only on the JLR-specific dataset (8ea1bf16).
"""

import polars as pl
from transforms.api import Check
from transforms import expectations as E

from .claim_part_item import ClaimPartItem


class ClaimPartItemJLR(ClaimPartItem):
    """ClaimPartItem schema extended with invoice_type and country for JLR."""

    SCHEMA = pl.Schema(
        {
            **dict(ClaimPartItem.SCHEMA),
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
            Check(E.primary_key(ClaimPartItem.claim_part_item_pk), f"{label}Primary key", on_error="FAIL"),
            Check(E.schema().equals(ClaimPartItemJLR.SCHEMA), f"{label}Schema", on_error="FAIL"),
        ]
