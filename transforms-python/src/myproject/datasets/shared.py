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

# Default mileage type when the source value is null or empty.
DEFAULT_MILEAGE_TYPE: str = "kilometer"

# The only values the Ontology property constraint allows.
VALID_MILEAGE_TYPES: set[str] = {"kilometer", "mile"}


def sanitize_mileage_type(df: pl.DataFrame, col: str = "mileage_type") -> pl.DataFrame:
    """Normalize mileage_type values from upstream customer repos.

    1. Strips whitespace and lowercases for fuzzy matching.
    2. Maps known aliases via MILEAGE_TYPE_MAP (e.g. "km" → "kilometer").
    3. Replaces null / empty strings with DEFAULT_MILEAGE_TYPE.
    4. Raises ValueError if unknown values remain after mapping, so the
       build fails loudly instead of silently pushing bad data to the Ontology.
    """
    if col not in df.columns:
        return df

    # Normalize: strip + lowercase, then map
    normalized = pl.col(col).str.strip_chars().str.to_lowercase()

    # Build a when/then chain from MILEAGE_TYPE_MAP
    expr = pl.when(normalized.is_null() | (normalized == "")).then(pl.lit(DEFAULT_MILEAGE_TYPE))
    for raw_val, clean_val in MILEAGE_TYPE_MAP.items():
        expr = expr.when(normalized == raw_val.lower()).then(pl.lit(clean_val))
    expr = expr.otherwise(normalized)  # keep original (will be caught below)

    df = df.with_columns(expr.alias(col))

    # Validate: reject any value not in the allowed set
    remaining = df.filter(~pl.col(col).is_in(VALID_MILEAGE_TYPES))
    if remaining.height > 0:
        bad_vals = remaining[col].unique().to_list()
        raise ValueError(
            f"Found {remaining.height} rows with unknown {col} values after mapping: {bad_vals}. "
            f"Add them to MILEAGE_TYPE_MAP in shared.py."
        )

    return df
