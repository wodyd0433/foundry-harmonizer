import polars as pl
from ...schemas.warranty_claim import WarrantyClaim


COUNTRY_MAP = {"USA": "UNITED STATES", "undefined": None, "null": None, "": None}


def build_project_lookup(
    case_project_map: pl.DataFrame,
    manual_excel_map: pl.DataFrame,
) -> pl.DataFrame:
    """Build a unified case_number → project lookup from both authoritative sources.

    This allows the harmonization layer to always use the latest project mapping
    without requiring a full reprocess of the upstream incremental parse_swrs_excel
    transform.
    """
    swrs_projects = case_project_map.select(
        pl.col("case_number"),
        pl.col("project").alias("_authoritative_project"),
    )
    manual_projects = manual_excel_map.select(
        pl.col("manual_SWRS_code").alias("case_number"),
        pl.col("project").alias("_authoritative_project"),
    )
    return pl.concat([swrs_projects, manual_projects]).unique(subset=["case_number"])


def override_project(df: pl.DataFrame, project_lookup: pl.DataFrame, project_col: str = "project") -> pl.DataFrame:
    """Override the project column using the authoritative project lookup."""
    return (
        df.join(project_lookup, on="case_number", how="left")
        .with_columns(
            pl.coalesce(pl.col("_authoritative_project"), pl.col(project_col)).alias(project_col),
        )
        .drop("_authoritative_project")
    )


def resolve_invoice_id(debit_col: str, filename_col: str) -> pl.Expr:
    """Resolve the stable FCA invoice identifier used by Claims and items."""
    debit = pl.col(debit_col).cast(pl.Utf8).str.strip_chars()
    filename_fallback = (
        pl.col(filename_col)
        .cast(pl.Utf8)
        .str.extract(r"^([^_]+)_", 1)
        .str.strip_chars()
    )
    return (
        pl.when(debit.is_not_null() & (debit != ""))
        .then(debit)
        .otherwise(filename_fallback)
    )


def generate_canonical_invoice_key(
    project_col: str,
    resolved_invoice_id_col: str,
    invoice_date_col: str,
) -> pl.Expr:
    """Build the deterministic FCA logical-invoice key."""
    return pl.concat_str(
        [
            pl.col(project_col).cast(pl.Utf8).str.strip_chars(),
            pl.col(resolved_invoice_id_col).cast(pl.Utf8).str.strip_chars(),
            pl.col(invoice_date_col).cast(pl.Date, strict=False).dt.strftime("%Y-%m-%d"),
        ],
        separator="-",
    )


def generate_claim_pk(customer_id_col: str, vin_col: str, claim_col: str) -> pl.Expr:
    """Preserve the legacy three-component Claim key contract."""
    return pl.col(customer_id_col) + pl.lit("-") + pl.col(vin_col) + pl.lit("-") + pl.col(claim_col)


def generate_invoice_aware_claim_pk(
    customer_id_col: str,
    vin_col: str,
    claim_col: str,
    canonical_invoice_key_col: str,
) -> pl.Expr:
    """Build the FCA RU/DT/WS invoice-aware Claim primary key."""
    return pl.concat_str(
        [
            pl.col(customer_id_col).cast(pl.Utf8).str.strip_chars(),
            pl.col(vin_col).cast(pl.Utf8).str.strip_chars(),
            pl.col(claim_col).cast(pl.Utf8).str.strip_chars(),
            pl.col(canonical_invoice_key_col).cast(pl.Utf8),
        ],
        separator="-",
    )


def add_invoice_aware_claim_identity(
    df: pl.DataFrame,
    *,
    customer_id: str,
    customer_id_col: str,
    vin_col: str,
    claim_col: str,
    debit_col: str,
    filename_col: str,
    project_col: str,
    invoice_date_col: str,
    claim_pk_col: str,
    resolved_invoice_id_col: str = "_resolved_invoice_id",
    canonical_invoice_key_col: str = "_canonical_invoice_key",
) -> pl.DataFrame:
    """Attach the shared FCA invoice identity and invoice-aware Claim PK."""
    with_invoice_id = df.with_columns(
        pl.lit(customer_id).alias(customer_id_col),
        resolve_invoice_id(debit_col, filename_col).alias(resolved_invoice_id_col),
    )
    with_invoice_key = with_invoice_id.with_columns(
        generate_canonical_invoice_key(
            project_col,
            resolved_invoice_id_col,
            invoice_date_col,
        ).alias(canonical_invoice_key_col),
    )
    return with_invoice_key.with_columns(
        generate_invoice_aware_claim_pk(
            customer_id_col,
            vin_col,
            claim_col,
            canonical_invoice_key_col,
        ).alias(claim_pk_col),
    )


def add_deterministic_group_index(
    df: pl.DataFrame,
    *,
    value_col: str,
    group_cols: list[str],
    order_cols: list[str],
    index_col: str,
) -> pl.DataFrame:
    """Assign stable within-group indices using source-content ordering."""
    sort_cols = list(dict.fromkeys([*group_cols, *order_cols]))
    return df.sort(sort_cols, nulls_last=True).with_columns(
        pl.cum_count(value_col).over(*group_cols).alias(index_col),
    )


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
    # - Date gap > tolerance AND mileage gap > tolerance
    #   (i.e., claims stay in the same group if EITHER date OR mileage is within tolerance)
    sorted_df = sorted_df.with_columns(
        (
            pl.col("_date_diff").is_null()
            | (
                (pl.col("_date_diff").abs() > date_tolerance_days)
                & (pl.col("_mileage_diff").abs() > mileage_tolerance)
            )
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
