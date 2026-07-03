"""GM Claim Part Item — Unified part-level table from BOLT + VITM invoices.
- 모든 입력 컬럼명 자동 정규화 (소문자 snake_case)
"""
import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.claim_part_item import ClaimPartItem
from ...schemas.customer import Customer


# ---------------------------------------------------------------------------
# 컬럼명 정규화
# ---------------------------------------------------------------------------
_SPECIAL_COL_MAP = {
    'Vehicle_Odometer_-_Miles': 'vehicle_odometer_miles',
    'Vehicle_Odometer_-_Kilometer': 'vehicle_odometer_km',
    'Non-Causal_Part_Number': 'non_causal_part_number',
    'Non-Causal_Part_Number_Description': 'non_causal_part_number_description',
    'Non-Causal_Part_Qty': 'non_causal_part_qty',
    '50pct_Supplier_Allocation_Amount': 'supplier_allocation_amount_50pct',
    'Module/pack': 'module_pack',
}


def _normalize_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Normalize all column names to lowercase snake_case."""
    rename_map = {}
    for c in df.columns:
        new_name = _SPECIAL_COL_MAP.get(c, c.lower().replace('-', '_').replace(' ', '_').replace('/', '_'))
        if new_name != c:
            rename_map[c] = new_name
    return df.rename(rename_map) if rename_map else df


# Unified component mapping
_COMPONENT_MAP = {
    "847.01.02": "PBIH",
    "847.01": "VIM",
    "131.01.01": "BECM",
    "133": "SPC",
    "846.01.01": "Module",
    "846.01": "Pack",
    "846.03": "BDU",
}


# Action-Dealer: Campaign Number → Component mapping
_DEALER_COMPONENT_MAP = {
    "N202323690": "Software", "N202311730": "Software", "N202311731": "Software",
    "N212343880": "Software", "N212345940": "Software", "N212343883": "Software",
    "N212345750": "Software", "N212345751": "Software", "N212345944": "Software",
    "N212345945": "Software",
    "N212343881": "Battery Replacement", "N212345941": "Battery Replacement",
    "N212343882": "Battery Replacement", "N212345942": "Battery Replacement",
    "N212345943": "Battery Replacement", "N212345946": "Battery Replacement",
    "WTY": "Battery Replacement",
}


def _build_dealer_component_expr() -> pl.Expr:
    """Build component mapping expression for Action-Dealer from campaign_number."""
    expr = pl.lit("Other")
    for campaign, component in reversed(list(_DEALER_COMPONENT_MAP.items())):
        expr = pl.when(pl.col("campaign_number") == campaign).then(pl.lit(component)).otherwise(expr)
    return expr.alias("_dealer_component")


def _safe_float(col_name: str) -> pl.Expr:
    """Safely cast to Float64. Works with both String and numeric inputs."""
    return pl.col(col_name).cast(pl.Float64, strict=False)


def _build_component_expr() -> pl.Expr:
    """Build component mapping expression from _COMPONENT_MAP."""
    expr = pl.lit("Other")
    for vpps, component in reversed(list(_COMPONENT_MAP.items())):
        expr = pl.when(pl.col("_vpps") == vpps).then(pl.lit(component)).otherwise(expr)
    return expr.alias("_component")


def _process_source(df: pl.DataFrame, project: str) -> pl.DataFrame:
    """Process a single source into ClaimPartItem schema."""

    # 컬럼명 정규화
    df = _normalize_columns(df)

    # Prepare common columns
    df = df.with_columns(
        (pl.lit("GM-") + pl.col("bill_number") + pl.lit("-") + pl.col("transaction_number").cast(pl.Int64).cast(pl.Utf8) + pl.lit("-General")).alias("_claim_pk"),
        _safe_float("technical_factor_pct").alias("_tf_pct"),
        _safe_float("part_cost_usd").alias("_part_cost"),
        pl.col("labor_vpps").fill_null(pl.lit("UNKNOWN")).alias("_vpps"),
    )
    df = df.with_columns(
        (pl.col("_tf_pct") / 100.0 * 0.5).alias("_tf"),
        _build_component_expr(),
    )

    # -------------------------------------------------------
    # 1. Causal Part rows
    # -------------------------------------------------------
    causal = (
        df.filter(pl.col("causal_part_nbr").is_not_null())
        .select(
            pl.col("_claim_pk"),
            pl.col("vin"),
            pl.col("causal_part_nbr").alias("_part_number"),
            pl.col("causal_part_name").alias("_part_description"),
            _safe_float("causal_part_qty").round(0).cast(pl.Int64, strict=False).alias("_quantity"),
            pl.col("_part_cost"),
            pl.col("_tf"),
            pl.col("_component"),
            pl.lit("CAUSAL").alias("_line_type"),
        )
    )

    # -------------------------------------------------------
    # 2. Non-Causal Part rows
    # -------------------------------------------------------
    non_causal = (
        df.filter(pl.col("non_causal_part_number").is_not_null())
        .select(
            pl.col("_claim_pk"),
            pl.col("vin"),
            pl.col("non_causal_part_number").alias("_part_number"),
            pl.col("non_causal_part_number_description").alias("_part_description"),
            _safe_float("non_causal_part_qty").round(0).cast(pl.Int64, strict=False).alias("_quantity"),
            pl.lit(None).cast(pl.Float64).alias("_part_cost"),
            pl.col("_tf"),
            pl.col("_component"),
            pl.lit("NON_CAUSAL").alias("_line_type"),
        )
    )

    # -------------------------------------------------------
    # 3. Stack and build final schema
    # -------------------------------------------------------
    stacked = pl.concat([causal, non_causal], how="vertical")

    result = stacked.select(
        pl.concat_str(
            [pl.col("_claim_pk"), pl.col("_part_number"), pl.col("_line_type")],
            separator="-",
        ).alias(ClaimPartItem.claim_part_item_pk),
        pl.col("_claim_pk").alias(ClaimPartItem.claim_pk),
        pl.col("vin").alias(ClaimPartItem.vin),
        pl.lit(Customer.GM).alias(ClaimPartItem.customer_id),
        pl.col("_part_number").alias(ClaimPartItem.part_number),
        pl.col("_part_description").alias(ClaimPartItem.part_description),
        pl.col("_quantity").alias(ClaimPartItem.quantity),
        pl.col("_part_cost").alias(ClaimPartItem.part_cost),
        pl.lit("USD").alias(ClaimPartItem.currency_code),
        pl.lit(1.0).alias(ClaimPartItem.exchange_rate_to_usd),
        pl.col("_part_cost").alias(ClaimPartItem.part_cost_usd),
        pl.lit(None).cast(pl.Date).alias(ClaimPartItem.paid_date),
        pl.col("_tf").alias(ClaimPartItem.technical_factor),
        (pl.col("_part_cost") * pl.col("_tf")).alias(ClaimPartItem.part_cost_tf),
        (pl.col("_part_cost") * pl.col("_tf")).alias(ClaimPartItem.part_cost_usd_tf),
        pl.lit(project).alias(ClaimPartItem.project),
        pl.col("_component").alias(ClaimPartItem.component),
    )

    return result


def _process_action_dealer_part(df: pl.DataFrame, project: str) -> pl.DataFrame:
    """Process Action-Dealer (Exhibit D) into ClaimPartItem schema."""

    df = _normalize_columns(df)
    df = df.filter(pl.col("vin").is_not_null())

    df = df.with_columns(_safe_float("partcost").alias("_part_cost"))
    df = df.filter(pl.col("_part_cost").is_not_null() & (pl.col("_part_cost") > 0))

    if df.height == 0:
        return pl.DataFrame(schema={
            ClaimPartItem.claim_part_item_pk: pl.Utf8,
            ClaimPartItem.claim_pk: pl.Utf8,
            ClaimPartItem.vin: pl.Utf8,
            ClaimPartItem.customer_id: pl.Utf8,
            ClaimPartItem.part_number: pl.Utf8,
            ClaimPartItem.part_description: pl.Utf8,
            ClaimPartItem.quantity: pl.Int64,
            ClaimPartItem.part_cost: pl.Float64,
            ClaimPartItem.currency_code: pl.Utf8,
            ClaimPartItem.exchange_rate_to_usd: pl.Float64,
            ClaimPartItem.part_cost_usd: pl.Float64,
            ClaimPartItem.paid_date: pl.Date,
            ClaimPartItem.technical_factor: pl.Float64,
            ClaimPartItem.part_cost_tf: pl.Float64,
            ClaimPartItem.part_cost_usd_tf: pl.Float64,
            ClaimPartItem.project: pl.Utf8,
            ClaimPartItem.component: pl.Utf8,
        })

    # Strip leading zeros from src_txn_id (e.g. "001538901309" → "1538901309")
    df = df.with_columns(pl.col("src_txn_id").cast(pl.Int64).cast(pl.Utf8))

    # --- _seq: mirror Warranty Claim table logic for duplicate src_txn_id ---
    df = df.with_row_index("_row_idx")
    _part_id = (
        pl.when(
            pl.col("causal_partno").is_not_null()
            & (pl.col("causal_partno") != "")
            & (pl.col("causal_partno") != "0")
            & (pl.col("causal_partno") != "null")
        ).then(pl.col("causal_partno")).otherwise(pl.lit("UNSPECIFIED"))
    )
    df = df.with_columns(
        (pl.col("_row_idx") - pl.col("_row_idx").min().over("src_txn_id", _part_id) + 1)
        .cast(pl.Int64).alias("_seq"),
    )
    df = df.drop("_row_idx")

    df = df.with_columns(
        (
            pl.lit("GM-")
            + pl.col("src_txn_id").fill_null(pl.lit("UNKNOWN"))
            + pl.lit("-Action-Dealer")
            + pl.when(pl.col("_seq") > 1).then(pl.lit("-") + pl.col("_seq").cast(pl.Utf8)).otherwise(pl.lit(""))
        ).alias("_claim_pk"),
    )

    # Component mapping from campaign_number
    df = df.with_columns(_build_dealer_component_expr())

    df = df.with_columns(
        pl.when(
            pl.col("causal_partno").is_not_null()
            & (pl.col("causal_partno") != "")
            & (pl.col("causal_partno") != "0")
            & (pl.col("causal_partno") != "null")
        ).then(pl.col("causal_partno")).otherwise(pl.lit("UNSPECIFIED")).alias("_part_number"),
        pl.when(
            pl.col("causal_part_nm").is_not_null()
            & (pl.col("causal_part_nm") != "")
            & (pl.col("causal_part_nm") != "0")
            & (pl.col("causal_part_nm") != "null")
        ).then(pl.col("causal_part_nm")).otherwise(pl.lit("Unspecified Part")).alias("_part_description"),
    )

    result = df.select(
        (pl.col("_claim_pk") + pl.lit("-") + pl.col("_part_number") + pl.lit("-PART")).alias(ClaimPartItem.claim_part_item_pk),
        pl.col("_claim_pk").alias(ClaimPartItem.claim_pk),
        pl.col("vin").alias(ClaimPartItem.vin),
        pl.lit(Customer.GM).alias(ClaimPartItem.customer_id),
        pl.col("_part_number").alias(ClaimPartItem.part_number),
        pl.col("_part_description").alias(ClaimPartItem.part_description),
        pl.lit(1).cast(pl.Int64).alias(ClaimPartItem.quantity),
        pl.col("_part_cost").alias(ClaimPartItem.part_cost),
        pl.lit("USD").alias(ClaimPartItem.currency_code),
        pl.lit(1.0).alias(ClaimPartItem.exchange_rate_to_usd),
        pl.col("_part_cost").alias(ClaimPartItem.part_cost_usd),
        pl.lit(None).cast(pl.Date).alias(ClaimPartItem.paid_date),
        pl.lit(1.0).alias(ClaimPartItem.technical_factor),
        pl.col("_part_cost").alias(ClaimPartItem.part_cost_tf),
        pl.col("_part_cost").alias(ClaimPartItem.part_cost_usd_tf),
        pl.lit(project).alias(ClaimPartItem.project),
        pl.col("_dealer_component").alias(ClaimPartItem.component),
    )

    return result


@transform.using(
    output_dataset=Output("ri.foundry.main.dataset.7085b332-7a83-4aa2-b262-3998e075d3df", checks=ClaimPartItem.checks()),
    bolt_source=Input("ri.foundry.main.dataset.4cd837f2-3c0e-4441-95ed-645ecb948705"),
    vitm_source=Input("ri.foundry.main.dataset.2dd49e84-f5b1-40ae-ae10-c1ad231c51c8"),
    bolt_dealer=Input("ri.foundry.main.dataset.21a6149e-291a-453d-bd5b-f03360d6d38f"),
)
def compute(output_dataset, bolt_source, vitm_source, bolt_dealer):
    bolt_df = _process_source(bolt_source.polars(), project="BOLT")
    vitm_df = _process_source(vitm_source.polars(), project="VITM")
    dealer_df = _process_action_dealer_part(bolt_dealer.polars(), project="BOLT")

    result = pl.concat([bolt_df, vitm_df, dealer_df], how="diagonal")
    output_dataset.write_table(result)
