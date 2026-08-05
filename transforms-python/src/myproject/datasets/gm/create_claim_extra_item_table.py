"""GM Claim Extra Item — Unified extra cost table from BOLT + VITM invoices.
- 모든 입력 컬럼명 자동 정규화 (소문자 snake_case)
"""
import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.claim_extra_item import ClaimExtraItem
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


# Extra cost categories (using lowercase column names after normalization)
_EXTRA_CATEGORIES = [
    ("misc_cost_usd", "MISC", "Miscellaneous Cost"),
    ("towing_cost_usd", "TOWING", "Towing Cost"),
    ("alt_transportation_cost_usd", "ALT_TRANSPORT", "Alternate Transportation Cost"),
    ("admin_cost_usd", "ADMIN", "Administrative Cost"),
    ("tax_cost_usd", "TAX", "Tax Cost"),
]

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
    """Process a single source into ClaimExtraItem schema."""

    # 컬럼명 정규화
    df = _normalize_columns(df)

    # Prepare common columns
    df = df.with_columns(
        (pl.lit("GM-") + pl.col("invoice_id") + pl.lit("-") + pl.col("transaction_number").cast(pl.Int64).cast(pl.Utf8) + pl.lit("-General")).alias("_claim_pk"),
        _safe_float("technical_factor_pct").alias("_tf_pct"),
        pl.col("labor_vpps").fill_null(pl.lit("UNKNOWN")).alias("_vpps"),
    )
    df = df.with_columns(
        (pl.col("_tf_pct") / 100.0 * 0.5).alias("_tf"),
        _build_component_expr(),
    )

    frames = []
    for cost_col, code, description in _EXTRA_CATEGORIES:
        if cost_col not in df.columns:
            continue
        cat = (
            df.with_columns(_safe_float(cost_col).alias("_extra_cost"))
            .filter(pl.col("_extra_cost").is_not_null() & (pl.col("_extra_cost") > 0))
            .select(
                pl.col("_claim_pk"),
                pl.col("vin"),
                pl.lit(code).alias("_extra_code"),
                pl.lit(description).alias("_extra_description"),
                pl.col("_extra_cost"),
                pl.col("_tf"),
                pl.col("_component"),
            )
        )
        frames.append(cat)

    stacked = pl.concat(frames, how="vertical")
    # Dedup: source may contain duplicate rows for the same transaction;
    # after QDAP enrichment null-cost duplicates can pass the >0 filter.
    stacked = stacked.unique(subset=["_claim_pk", "_extra_code"])

    result = stacked.select(
        pl.concat_str([pl.col("_claim_pk"), pl.col("_extra_code")], separator="-").alias(ClaimExtraItem.claim_extra_item_pk),
        pl.col("_claim_pk").alias(ClaimExtraItem.claim_pk),
        pl.col("vin").alias(ClaimExtraItem.vin),
        pl.lit(Customer.GM).alias(ClaimExtraItem.customer_id),
        pl.col("_extra_code").alias(ClaimExtraItem.extra_code),
        pl.col("_extra_description").alias(ClaimExtraItem.extra_description),
        pl.col("_extra_cost").alias(ClaimExtraItem.extra_cost),
        pl.lit("USD").alias(ClaimExtraItem.currency_code),
        pl.lit(1.0).alias(ClaimExtraItem.exchange_rate_to_usd),
        pl.col("_extra_cost").alias(ClaimExtraItem.extra_cost_usd),
        pl.lit(None).cast(pl.Date).alias(ClaimExtraItem.paid_date),
        pl.col("_tf").alias(ClaimExtraItem.technical_factor),
        (pl.col("_extra_cost") * pl.col("_tf")).alias(ClaimExtraItem.extra_cost_tf),
        (pl.col("_extra_cost") * pl.col("_tf")).alias(ClaimExtraItem.extra_cost_usd_tf),
        pl.lit(project).alias(ClaimExtraItem.project),
        pl.col("_component").alias(ClaimExtraItem.component),
    )

    return result


# Action Battery extra cost categories
_ACTION_BATTERY_EXTRA_CATEGORIES = [
    ("freight", "FREIGHT", "Freight / Shipping Cost"),
    ("processing_fee", "PROCESSING_FEE", "Processing Fee"),
    ("middle_east_tax", "TAX", "Tax Cost"),
]


def _process_action_battery(df: pl.DataFrame, project: str) -> pl.DataFrame:
    """Process Action Battery Part Replacement into ClaimExtraItem schema."""

    df = _normalize_columns(df)
    df = df.filter(pl.col("vin").is_not_null())
    df = df.unique(subset=["vin", "job_card_date"])

    df = df.with_columns(
        (
            pl.lit("GM-") + pl.col("vin") + pl.lit("-")
            + pl.col("job_card_date").cast(pl.Utf8).fill_null(pl.lit("")).str.slice(0, 10)
            + pl.lit("-Action-Battery")
        ).alias("_claim_pk"),
    )

    frames = []
    for cost_col, code, description in _ACTION_BATTERY_EXTRA_CATEGORIES:
        if cost_col not in df.columns:
            continue
        cat = (
            df.with_columns(_safe_float(cost_col).alias("_extra_cost"))
            .filter(pl.col("_extra_cost").is_not_null() & (pl.col("_extra_cost") > 0))
            .select(
                pl.col("_claim_pk"),
                pl.col("vin"),
                pl.lit(code).alias("_extra_code"),
                pl.lit(description).alias("_extra_description"),
                pl.col("_extra_cost"),
                pl.lit(1.0).alias("_tf"),
                pl.lit("Pack").alias("_component"),
            )
        )
        frames.append(cat)

    if not frames:
        return pl.DataFrame(schema={
            ClaimExtraItem.claim_extra_item_pk: pl.Utf8,
            ClaimExtraItem.claim_pk: pl.Utf8,
            ClaimExtraItem.vin: pl.Utf8,
            ClaimExtraItem.customer_id: pl.Utf8,
            ClaimExtraItem.extra_code: pl.Utf8,
            ClaimExtraItem.extra_description: pl.Utf8,
            ClaimExtraItem.extra_cost: pl.Float64,
            ClaimExtraItem.currency_code: pl.Utf8,
            ClaimExtraItem.exchange_rate_to_usd: pl.Float64,
            ClaimExtraItem.extra_cost_usd: pl.Float64,
            ClaimExtraItem.paid_date: pl.Date,
            ClaimExtraItem.technical_factor: pl.Float64,
            ClaimExtraItem.extra_cost_tf: pl.Float64,
            ClaimExtraItem.extra_cost_usd_tf: pl.Float64,
            ClaimExtraItem.project: pl.Utf8,
            ClaimExtraItem.component: pl.Utf8,
        })

    stacked = pl.concat(frames, how="vertical")

    result = stacked.select(
        pl.concat_str([pl.col("_claim_pk"), pl.col("_extra_code")], separator="-").alias(ClaimExtraItem.claim_extra_item_pk),
        pl.col("_claim_pk").alias(ClaimExtraItem.claim_pk),
        pl.col("vin").alias(ClaimExtraItem.vin),
        pl.lit(Customer.GM).alias(ClaimExtraItem.customer_id),
        pl.col("_extra_code").alias(ClaimExtraItem.extra_code),
        pl.col("_extra_description").alias(ClaimExtraItem.extra_description),
        pl.col("_extra_cost").alias(ClaimExtraItem.extra_cost),
        pl.lit("USD").alias(ClaimExtraItem.currency_code),
        pl.lit(1.0).alias(ClaimExtraItem.exchange_rate_to_usd),
        pl.col("_extra_cost").alias(ClaimExtraItem.extra_cost_usd),
        pl.lit(None).cast(pl.Date).alias(ClaimExtraItem.paid_date),
        pl.col("_tf").alias(ClaimExtraItem.technical_factor),
        (pl.col("_extra_cost") * pl.col("_tf")).alias(ClaimExtraItem.extra_cost_tf),
        (pl.col("_extra_cost") * pl.col("_tf")).alias(ClaimExtraItem.extra_cost_usd_tf),
        pl.lit(project).alias(ClaimExtraItem.project),
        pl.col("_component").alias(ClaimExtraItem.component),
    )

    return result


# Action Dealer extra cost categories
_ACTION_DEALER_EXTRA_CATEGORIES = [
    ("misc_cost", "MISC", "Miscellaneous Cost"),
    ("towing_cost", "TOWING", "Towing Cost"),
    ("alt_transportation_cost", "ALT_TRANSPORT", "Alternate Transportation Cost"),
    ("admin_cost", "ADMIN", "Administrative Cost"),
]


def _process_action_dealer_extra(df: pl.DataFrame, project: str) -> pl.DataFrame:
    """Process Action-Dealer (Exhibit D) into ClaimExtraItem schema."""

    df = _normalize_columns(df)
    df = df.filter(pl.col("vin").is_not_null())

    # src_txn_id는 upstream에서 transaction_number로 rename+leading zeros 제거됨

    # --- _seq: mirror Warranty Claim table logic for duplicate transaction_number ---
    df = df.with_row_index("_row_idx")
    df = df.with_columns(
        (pl.col("_row_idx") - pl.col("_row_idx").min().over("transaction_number") + 1)
        .cast(pl.Int64).alias("_seq"),
    )
    df = df.drop("_row_idx")

    df = df.with_columns(
        (
            pl.lit("GM-")
            + pl.col("transaction_number").fill_null(pl.lit("UNKNOWN"))
            + pl.lit("-Action-Dealer")
            + pl.when(pl.col("_seq") > 1).then(pl.lit("-") + pl.col("_seq").cast(pl.Utf8)).otherwise(pl.lit(""))
        ).alias("_claim_pk"),
    )

    # Component mapping from campaign_number
    df = df.with_columns(_build_dealer_component_expr())

    frames = []
    for cost_col, code, description in _ACTION_DEALER_EXTRA_CATEGORIES:
        if cost_col not in df.columns:
            continue
        cat = (
            df.with_columns(_safe_float(cost_col).alias("_extra_cost"))
            .filter(pl.col("_extra_cost").is_not_null() & (pl.col("_extra_cost") > 0))
            .select(
                pl.col("_claim_pk"),
                pl.col("vin"),
                pl.lit(code).alias("_extra_code"),
                pl.lit(description).alias("_extra_description"),
                pl.col("_extra_cost"),
                pl.lit(1.0).alias("_tf"),
                pl.col("_dealer_component").alias("_component"),
            )
        )
        frames.append(cat)

    if not frames:
        return pl.DataFrame(schema={
            ClaimExtraItem.claim_extra_item_pk: pl.Utf8,
            ClaimExtraItem.claim_pk: pl.Utf8,
            ClaimExtraItem.vin: pl.Utf8,
            ClaimExtraItem.customer_id: pl.Utf8,
            ClaimExtraItem.extra_code: pl.Utf8,
            ClaimExtraItem.extra_description: pl.Utf8,
            ClaimExtraItem.extra_cost: pl.Float64,
            ClaimExtraItem.currency_code: pl.Utf8,
            ClaimExtraItem.exchange_rate_to_usd: pl.Float64,
            ClaimExtraItem.extra_cost_usd: pl.Float64,
            ClaimExtraItem.paid_date: pl.Date,
            ClaimExtraItem.technical_factor: pl.Float64,
            ClaimExtraItem.extra_cost_tf: pl.Float64,
            ClaimExtraItem.extra_cost_usd_tf: pl.Float64,
            ClaimExtraItem.project: pl.Utf8,
            ClaimExtraItem.component: pl.Utf8,
        })

    stacked = pl.concat(frames, how="vertical")

    result = stacked.select(
        pl.concat_str([pl.col("_claim_pk"), pl.col("_extra_code")], separator="-").alias(ClaimExtraItem.claim_extra_item_pk),
        pl.col("_claim_pk").alias(ClaimExtraItem.claim_pk),
        pl.col("vin").alias(ClaimExtraItem.vin),
        pl.lit(Customer.GM).alias(ClaimExtraItem.customer_id),
        pl.col("_extra_code").alias(ClaimExtraItem.extra_code),
        pl.col("_extra_description").alias(ClaimExtraItem.extra_description),
        pl.col("_extra_cost").alias(ClaimExtraItem.extra_cost),
        pl.lit("USD").alias(ClaimExtraItem.currency_code),
        pl.lit(1.0).alias(ClaimExtraItem.exchange_rate_to_usd),
        pl.col("_extra_cost").alias(ClaimExtraItem.extra_cost_usd),
        pl.lit(None).cast(pl.Date).alias(ClaimExtraItem.paid_date),
        pl.col("_tf").alias(ClaimExtraItem.technical_factor),
        (pl.col("_extra_cost") * pl.col("_tf")).alias(ClaimExtraItem.extra_cost_tf),
        (pl.col("_extra_cost") * pl.col("_tf")).alias(ClaimExtraItem.extra_cost_usd_tf),
        pl.lit(project).alias(ClaimExtraItem.project),
        pl.col("_component").alias(ClaimExtraItem.component),
    )

    return result


# E101A extra cost categories (QDAP 비용 분리 — _usd suffix 없음)
# TAX 제외: QDAP totalcost에 포함되지 않음
# LOGISTIC/CRATE/PACK 추가: E101A 고유 비용
_E101A_EXTRA_CATEGORIES = [
    ("misc_cost", "MISC", "Miscellaneous Cost"),
    ("deductible_cost", "DEDUCTIBLE", "Deductible Cost"),
    ("towing_cost", "TOWING", "Towing Cost"),
    ("alt_transportation_cost", "ALT_TRANSPORT", "Alternate Transportation Cost"),
    ("admin_cost", "ADMIN", "Administrative Cost"),
    ("buyback_admin_cost", "BUYBACK_ADMIN", "Buyback Administrative Cost"),
    ("logistics_inbound", "LOGISTIC", "Logistics Inbound Cost"),
    ("crate_costs", "CRATE", "Crate Cost"),
    ("pack_cost_once_per_vin", "PACK", "Pack Cost Once per VIN"),
]


def _process_e101a_extra(df: pl.DataFrame, project: str) -> pl.DataFrame:
    """Process E101A Invoice-QDAP Join into ClaimExtraItem schema.

    E101A has: misc_cost, deductible_cost, towing_cost, alt_transportation_cost,
    admin_cost, buyback_admin_cost, tax_cost (without _usd suffix).
    TF not yet available. Component not yet assigned.
    """
    df = _normalize_columns(df)

    df = df.with_columns(
        (
            pl.lit("GM-") + pl.col("invoice_id").fill_null(pl.lit("E101A")) + pl.lit("-")
            + pl.col("transaction_number").cast(pl.Utf8)
            + pl.when(pl.col("transaction_seq").cast(pl.Int64, strict=False) > 1)
              .then(pl.lit("-") + pl.col("transaction_seq").cast(pl.Utf8))
              .otherwise(pl.lit(""))
            + pl.lit("-General")
        ).alias("_claim_pk"),
    )

    frames = []
    for cost_col, code, description in _E101A_EXTRA_CATEGORIES:
        if cost_col not in df.columns:
            continue
        # PACK: brand_new_pack 여부를 description에 반영
        if code == "PACK" and "brand_new_pack" in df.columns:
            desc_expr = (
                pl.when(pl.col("brand_new_pack") == "YES")
                .then(pl.lit("Pack Cost Once per VIN (Brand New)"))
                .otherwise(pl.lit(description))
            )
        else:
            desc_expr = pl.lit(description)

        cat = (
            df.with_columns(_safe_float(cost_col).alias("_extra_cost"))
            .filter(pl.col("_extra_cost").is_not_null() & (pl.col("_extra_cost") > 0))
            .select(
                pl.col("_claim_pk"),
                pl.col("vin"),
                pl.lit(code).alias("_extra_code"),
                desc_expr.alias("_extra_description"),
                pl.col("_extra_cost"),
            )
        )
        frames.append(cat)

    # QDAP 미매칭 행: claim_total_global_amt를 UNCLASSIFIED로 (비용 정합성 유지)
    if "labor_cost" in df.columns and "claim_total_global_amt" in df.columns:
        unmatched = (
            df.filter(
                pl.col("labor_cost").is_null()
                & pl.col("claim_total_global_amt").is_not_null()
                & (pl.col("claim_total_global_amt") != 0.0)
            )
            .with_columns(_safe_float("claim_total_global_amt").alias("_extra_cost"))
            .select(
                pl.col("_claim_pk"),
                pl.col("vin"),
                pl.lit("UNCLASSIFIED").alias("_extra_code"),
                pl.lit("Unclassified Cost (QDAP unmatched)").alias("_extra_description"),
                pl.col("_extra_cost"),
            )
        )
        if unmatched.height > 0:
            frames.append(unmatched)

    if not frames:
        return pl.DataFrame(schema={col: dtype for col, dtype in ClaimExtraItem.SCHEMA.items()})

    stacked = pl.concat(frames, how="vertical")
    stacked = stacked.unique(subset=["_claim_pk", "_extra_code"])

    result = stacked.select(
        pl.concat_str([pl.col("_claim_pk"), pl.col("_extra_code")], separator="-").alias(ClaimExtraItem.claim_extra_item_pk),
        pl.col("_claim_pk").alias(ClaimExtraItem.claim_pk),
        pl.col("vin").alias(ClaimExtraItem.vin),
        pl.lit(Customer.GM).alias(ClaimExtraItem.customer_id),
        pl.col("_extra_code").alias(ClaimExtraItem.extra_code),
        pl.col("_extra_description").alias(ClaimExtraItem.extra_description),
        pl.col("_extra_cost").alias(ClaimExtraItem.extra_cost),
        pl.lit("USD").alias(ClaimExtraItem.currency_code),
        pl.lit(1.0).alias(ClaimExtraItem.exchange_rate_to_usd),
        pl.col("_extra_cost").alias(ClaimExtraItem.extra_cost_usd),
        pl.lit(None).cast(pl.Date).alias(ClaimExtraItem.paid_date),
        pl.lit(None).cast(pl.Float64).alias(ClaimExtraItem.technical_factor),
        pl.col("_extra_cost").alias(ClaimExtraItem.extra_cost_tf),
        pl.col("_extra_cost").alias(ClaimExtraItem.extra_cost_usd_tf),
        pl.lit(project).alias(ClaimExtraItem.project),
        pl.lit(None).cast(pl.Utf8).alias(ClaimExtraItem.component),
    )

    return result


@transform.using(
    output_dataset=Output("ri.foundry.main.dataset.a7a7914c-7dd2-4c39-b379-a84e00888a76", checks=ClaimExtraItem.checks()),
    bolt_source=Input("ri.foundry.main.dataset.59379cf6-d8fa-4faf-9bb9-d777d75df815"),  # Bolt Invoice-QDAP Join
    vitm_source=Input("ri.foundry.main.dataset.a8b4f52c-9124-4d65-80e6-f8250d8c3fd7"),  # VITM Invoice-QDAP Join
    bolt_battery=Input("ri.foundry.main.dataset.86e92046-9448-4a98-a4dd-9b0fd892b3c7"),
    bolt_dealer=Input("ri.foundry.main.dataset.21a6149e-291a-453d-bd5b-f03360d6d38f"),
    e101a_source=Input("ri.foundry.main.dataset.28fcc50d-a31d-4c4a-9fa2-446c7e62ab57"),
)
def compute(output_dataset, bolt_source, vitm_source, bolt_battery, bolt_dealer, e101a_source):
    bolt_df = _process_source(bolt_source.polars(), project="BOLT")
    vitm_df = _process_source(vitm_source.polars(), project="VITM")
    battery_df = _process_action_battery(bolt_battery.polars(), project="BOLT")
    dealer_df = _process_action_dealer_extra(bolt_dealer.polars(), project="BOLT")
    e101a_df = _process_e101a_extra(e101a_source.polars(), project="E101A")

    result = pl.concat([bolt_df, vitm_df, battery_df, dealer_df, e101a_df], how="diagonal")
    output_dataset.write_table(result)
