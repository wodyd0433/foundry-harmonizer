"""Shared constants and utilities used across all customer dataset transforms."""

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
