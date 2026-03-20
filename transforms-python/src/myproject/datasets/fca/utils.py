import polars as pl
from ...schemas.warranty_claim import WarrantyClaim


COUNTRY_MAP = {"USA": "UNITED STATES", "undefined": None, "null": None, "": None}


def generate_claim_pk(customer_id_col: str, vin_col: str, claim_col: str) -> pl.Expr:
    return pl.col(customer_id_col) + pl.lit("-") + pl.col(vin_col) + pl.lit("-") + pl.col(claim_col)


def assign_repair_event_groups(
    claims_df: pl.DataFrame,
    customer_id: str,
    date_tolerance_days: int,
    mileage_tolerance: int,
) -> pl.DataFrame:
    """
    Assigns a repair_event_pk to each claim using fuzzy session-based grouping.

    Claims are grouped into the same repair event if consecutive claims
    (sorted by repair_date within a VIN) are within:
    - date_tolerance_days of each other
    - mileage_tolerance of each other

    Returns the input DataFrame with an added 'repair_event_pk' column.
    """
    # Sort by VIN and repair_date for session windowing
    sorted_df = claims_df.sort([WarrantyClaim.vin, WarrantyClaim.repair_date, WarrantyClaim.mileage])

    # Compute diffs to previous row within each VIN
    sorted_df = sorted_df.with_columns(
        pl.col(WarrantyClaim.repair_date).diff().over(WarrantyClaim.vin).dt.total_days().alias("_date_diff"),
        pl.col(WarrantyClaim.mileage).diff().over(WarrantyClaim.vin).alias("_mileage_diff"),
    )

    # A new group starts when:
    # - First row in VIN (null diff)
    # - Date gap > tolerance OR mileage gap > tolerance
    sorted_df = sorted_df.with_columns(
        (
            pl.col("_date_diff").is_null()
            | (pl.col("_date_diff").abs() > date_tolerance_days)
            | (pl.col("_mileage_diff").abs() > mileage_tolerance)
        ).alias("_new_group")
    )

    # Cumulative sum of new_group flags within each VIN gives group IDs
    sorted_df = sorted_df.with_columns(
        pl.col("_new_group").cast(pl.Int64).cum_sum().over(WarrantyClaim.vin).alias("_group_id")
    )

    # Get min repair_date per group to use in the deterministic PK
    sorted_df = sorted_df.with_columns(
        pl.col(WarrantyClaim.repair_date).min().over([WarrantyClaim.vin, "_group_id"]).alias("_group_repair_date")
    )

    # Build deterministic repair_event_pk: customer-vin-min_repair_date
    sorted_df = sorted_df.with_columns(
        (
            pl.lit(customer_id)
            + pl.lit("-")
            + pl.col(WarrantyClaim.vin)
            + pl.lit("-")
            + pl.col("_group_repair_date").cast(pl.Utf8)
        ).alias(WarrantyClaim.repair_event_pk)
    )

    # Drop temp columns
    sorted_df = sorted_df.drop(
        ["_date_diff", "_mileage_diff", "_new_group", "_group_id", "_group_repair_date"]
    )

    return sorted_df
