"""Shared constants and utilities used across all customer dataset transforms."""

import polars as pl


def sanitize_nan(df: pl.DataFrame) -> pl.DataFrame:
    """Replace NaN with null in all Float64 columns.

    The Ontology rejects NaN as an invalid Double value, so this should be
    called before writing any DataFrame that may contain NaN in numeric columns.
    """
    float_cols = [name for name, dtype in df.schema.items() if dtype == pl.Float64]
    if not float_cols:
        return df
    return df.with_columns(
        pl.when(pl.col(c).is_nan()).then(None).otherwise(pl.col(c)).alias(c) for c in float_cols
    )

# Maps raw mileage type codes from source systems to ECMA-402 unit identifiers.
# These values are used by the Mileage property's unitsPropertyId display formatting
# on the Repair Event and Warranty Claim object types.
#   "mile"      → displays as "mi"  (Foundry Intl.NumberFormat, short form)
#   "kilometer" → displays as "km"  (Foundry Intl.NumberFormat, short form)
MILEAGE_TYPE_MAP: dict[str, str] = {
    "M": "mile",
    "K": "kilometer",
    "km": "kilometer",
    "kilometer": "kilometer",  # BMW uses full word
    "kilometers": "kilometer",  # Handle plural form
    "mls": "mile",
    "mile": "mile",  # Handle full word
    "miles": "mile",  # Handle plural form
}

# Default mileage type when the source value is null.
DEFAULT_MILEAGE_TYPE: str = "kilometer"
