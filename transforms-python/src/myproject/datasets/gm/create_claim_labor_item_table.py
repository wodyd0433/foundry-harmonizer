"""GM Claim Labor Item — Unified aggregated labor table from BOLT + VITM invoices.

Produces 1 row per Transaction_ID with:
  - labor_code = pure VPPS code (e.g., 846.01.01)
  - labor_hours = BASE + SUPPLEMENTAL + OTHER hours (DIAGNOSTIC excluded as it has no cost)
  - labor_cost = BASE + SUPPLEMENTAL + OTHER costs
  - labor_description = formatted breakdown
- 모든 입력 컬럼명 자동 정규화 (소문자 snake_case)
"""
import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.claim_labor_item import ClaimLaborItem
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


_RATE_TOLERANCE = 0.5  # USD — rates within this are considered identical

# Unified component mapping (superset of BOLT + VITM)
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
    # Software campaigns
    "N202323690": "Software",
    "N202311730": "Software",
    "N202311731": "Software",
    "N212343880": "Software",
    "N212345940": "Software",
    "N212343883": "Software",
    "N212345750": "Software",
    "N212345751": "Software",
    "N212345944": "Software",
    "N212345945": "Software",
    # Battery Replacement campaigns
    "N212343881": "Battery Replacement",
    "N212345941": "Battery Replacement",
    "N212343882": "Battery Replacement",
    "N212345942": "Battery Replacement",
    "N212345943": "Battery Replacement",
    "N212345946": "Battery Replacement",
    # WTY (non-recall warranty)
    "WTY": "Battery Replacement",
}


def _build_dealer_component_expr() -> pl.Expr:
    """Build component mapping expression for Action-Dealer from campaign_number."""
    expr = pl.lit("Other")
    for campaign, component in reversed(list(_DEALER_COMPONENT_MAP.items())):
        expr = (
            pl.when(pl.col("campaign_number") == campaign)
            .then(pl.lit(component))
            .otherwise(expr)
        )
    return expr.alias("_component")


def _safe_float(col_name: str) -> pl.Expr:
    """Safely cast to Float64. Works with both String and numeric inputs."""
    return pl.col(col_name).cast(pl.Float64, strict=False)


def _positive_or_null(col: str) -> pl.Expr:
    """Return column value only if > 0, else null."""
    return pl.when(pl.col(col) > 0).then(pl.col(col)).otherwise(None)


def _build_component_expr() -> pl.Expr:
    """Build component mapping expression from _COMPONENT_MAP."""
    expr = pl.lit("Other")
    for vpps, component in reversed(list(_COMPONENT_MAP.items())):
        expr = pl.when(pl.col("_vpps") == vpps).then(pl.lit(component)).otherwise(expr)
    return expr.alias("_component")


def _process_source(df: pl.DataFrame, project: str) -> pl.DataFrame:
    """Process a single source into ClaimLaborItem schema."""

    # 컬럼명 정규화
    df = _normalize_columns(df)

    # --- Step 1: Parse all columns ---
    df = df.with_columns(
        (pl.lit("GM-") + pl.col("invoice_id") + pl.lit("-") + pl.col("transaction_number").cast(pl.Int64).cast(pl.Utf8) + pl.lit("-General"))
        .alias("_claim_pk"),
        pl.col("vin").alias("_vin"),
        pl.col("global_labor_code").fill_null(pl.lit("")).alias("_glc"),
        pl.col("global_labor_code_desc").fill_null(pl.lit("")).alias("_glc_desc"),
        pl.col("labor_vpps").fill_null(pl.lit("UNKNOWN")).alias("_vpps"),
        pl.col("labor_vpps_desc").fill_null(pl.lit("")).alias("_vpps_desc"),
        _safe_float("technical_factor_pct").alias("_tf_pct"),
        # Hours
        _safe_float("base_labor_hours").alias("_base_h_raw"),
        _safe_float("diagnostic_labor_hours").alias("_diag_h_raw"),
        _safe_float("supplemental_labor_hours").alias("_suppl_h_raw"),
        _safe_float("other_labor_hours").alias("_other_h_raw"),
        # Costs
        _safe_float("base_labor_cost_usd").alias("_base_c"),
        _safe_float("supplemental_labor_cost_usd").alias("_suppl_c"),
        _safe_float("other_labor_cost_usd").alias("_other_c"),
    )

    # Technical factor (×50% 반영: GM 계약 조건)
    df = df.with_columns((pl.col("_tf_pct") / 100.0 * 0.5).alias("_tf"))

    # Only keep positive hours
    df = df.with_columns(
        _positive_or_null("_base_h_raw").alias("_base_h"),
        _positive_or_null("_diag_h_raw").alias("_diag_h"),
        _positive_or_null("_suppl_h_raw").alias("_suppl_h"),
        _positive_or_null("_other_h_raw").alias("_other_h"),
    )

    # NOTE: No hours filter — claims with all hours=0 are kept so that
    # downstream rules (e.g. V1 Recall VIN + BECM) can still detect the
    # labor code even when no labor hours were billed.

    # --- Step 2: Compute rates per category ---
    df = df.with_columns(
        (pl.col("_base_c") / pl.col("_base_h")).alias("_rate_base"),
        (pl.col("_suppl_c") / pl.col("_suppl_h")).alias("_rate_suppl"),
        (pl.col("_other_c") / pl.col("_other_h")).alias("_rate_other"),
    )

    df = df.with_columns(
        pl.min_horizontal("_rate_base", "_rate_suppl", "_rate_other").alias("_min_rate"),
        pl.max_horizontal("_rate_base", "_rate_suppl", "_rate_other").alias("_max_rate"),
    )
    df = df.with_columns(
        ((pl.col("_max_rate") - pl.col("_min_rate")) > _RATE_TOLERANCE)
        .fill_null(False)
        .alias("_rates_differ"),
    )

    df = df.with_columns(
        pl.coalesce("_rate_base", "_rate_suppl", "_rate_other").alias("_rep_rate"),
    )

    # --- Step 3: Build labor_description ---
    base_str = (
        pl.when(pl.col("_base_h").is_not_null())
        .then(
            pl.when(pl.col("_rates_differ") & pl.col("_rate_base").is_not_null())
            .then(pl.format("B:{}h@${}/h, ", pl.col("_base_h").round(1), pl.col("_rate_base").round(1)))
            .otherwise(pl.format("B:{}h, ", pl.col("_base_h").round(1)))
        )
        .otherwise(pl.lit(""))
    )

    diag_str = (
        pl.when(pl.col("_diag_h").is_not_null())
        .then(pl.format("D:{}h, ", pl.col("_diag_h").round(1)))
        .otherwise(pl.lit(""))
    )

    suppl_str = (
        pl.when(pl.col("_suppl_h").is_not_null())
        .then(
            pl.when(pl.col("_rates_differ") & pl.col("_rate_suppl").is_not_null())
            .then(pl.format("S:{}h@${}/h, ", pl.col("_suppl_h").round(1), pl.col("_rate_suppl").round(1)))
            .otherwise(pl.format("S:{}h, ", pl.col("_suppl_h").round(1)))
        )
        .otherwise(pl.lit(""))
    )

    other_str = (
        pl.when(pl.col("_other_h").is_not_null())
        .then(
            pl.when(pl.col("_rates_differ") & pl.col("_rate_other").is_not_null())
            .then(pl.format("O:{}h@${}/h, ", pl.col("_other_h").round(1), pl.col("_rate_other").round(1)))
            .otherwise(pl.format("O:{}h, ", pl.col("_other_h").round(1)))
        )
        .otherwise(pl.lit(""))
    )

    df = df.with_columns(
        (base_str + diag_str + suppl_str + other_str).str.strip_suffix(", ").alias("_parts"),
    )

    # Build combined description prefix: "global_labor_code_desc / vpps_desc"
    df = df.with_columns(
        (pl.col("_glc_desc") + pl.lit(" / ") + pl.col("_vpps_desc"))
        .alias("_desc_prefix"),
    )

    df = df.with_columns(
        pl.when(pl.col("_rates_differ"))
        .then(pl.col("_desc_prefix") + pl.lit(" (") + pl.col("_parts") + pl.lit(")"))
        .when(pl.col("_rep_rate").is_not_null())
        .then(
            pl.col("_desc_prefix")
            + pl.lit(" (")
            + pl.col("_parts")
            + pl.lit(" | rate:$")
            + pl.col("_rep_rate").round(1).cast(pl.Utf8)
            + pl.lit("/h)")
        )
        .otherwise(pl.col("_desc_prefix") + pl.lit(" (") + pl.col("_parts") + pl.lit(")"))
        .alias("_labor_description"),
    )

    # --- Step 4: Compute aggregated costs ---
    df = df.with_columns(
        (
            pl.col("_base_h").fill_null(0)
            + pl.col("_suppl_h").fill_null(0)
            + pl.col("_other_h").fill_null(0)
        ).alias("_labor_hours"),
        (
            pl.col("_base_c").fill_null(0)
            + pl.col("_suppl_c").fill_null(0)
            + pl.col("_other_c").fill_null(0)
        ).alias("_labor_cost_raw"),
    )

    df = df.with_columns(
        pl.when(pl.col("_labor_hours") > 0).then(pl.col("_labor_hours")).otherwise(None).alias("_labor_hours"),
        pl.when(pl.col("_labor_cost_raw") > 0).then(pl.col("_labor_cost_raw")).otherwise(None).alias("_labor_cost"),
    )

    df = df.with_columns(
        pl.when(pl.col("_labor_hours").is_not_null() & (pl.col("_labor_hours") > 0))
        .then(pl.col("_labor_cost") / pl.col("_labor_hours"))
        .otherwise(None)
        .alias("_cost_per_hour"),
    )

    # --- Step 5: Component mapping ---
    df = df.with_columns(_build_component_expr())

    # --- Step 6: Output ---
    result = df.select(
        (pl.col("_claim_pk") + pl.lit("-") + pl.col("_vpps")).alias(ClaimLaborItem.claim_labor_item_pk),
        pl.col("_claim_pk").alias(ClaimLaborItem.claim_pk),
        pl.col("_vin").alias(ClaimLaborItem.vin),
        pl.lit(Customer.GM).alias(ClaimLaborItem.customer_id),
        (pl.col("_glc") + pl.lit(" / ") + pl.col("_vpps"))
        .alias(ClaimLaborItem.labor_code),
        pl.col("_labor_description").alias(ClaimLaborItem.labor_description),
        pl.col("_labor_hours").alias(ClaimLaborItem.labor_hours),
        pl.col("_labor_cost").alias(ClaimLaborItem.labor_cost),
        pl.col("_cost_per_hour").alias(ClaimLaborItem.cost_per_hour),
        pl.lit("USD").alias(ClaimLaborItem.currency_code),
        pl.lit(1.0).alias(ClaimLaborItem.exchange_rate_to_usd),
        pl.col("_labor_cost").alias(ClaimLaborItem.labor_cost_usd),
        pl.lit(None).cast(pl.Date).alias(ClaimLaborItem.paid_date),
        pl.col("_tf").alias(ClaimLaborItem.technical_factor),
        (pl.col("_labor_cost") * pl.col("_tf")).alias(ClaimLaborItem.labor_cost_tf),
        (pl.col("_labor_cost") * pl.col("_tf")).alias(ClaimLaborItem.labor_cost_usd_tf),
        pl.lit(project).alias(ClaimLaborItem.project),
        pl.col("_component").alias(ClaimLaborItem.component),
    )

    return result


def _process_action_dealer(df: pl.DataFrame, project: str) -> pl.DataFrame:
    """Process Action-Dealer (Exhibit D) into ClaimLaborItem schema."""

    df = _normalize_columns(df)

    df = df.filter(
        pl.col("vin").is_not_null()
        & pl.col("global_labor_code").is_not_null()
        & (pl.col("global_labor_code") != "")
    )

    df = df.with_columns(
        _safe_float("lbrcost").alias("_labor_cost"),
        _safe_float("totalcost").alias("_total_cost"),
    )

    # src_txn_id는 upstream에서 transaction_number로 rename+leading zeros 제거됨

    # --- _seq: mirror Warranty Claim table logic for duplicate transaction_number ---
    df = df.with_row_index("_row_idx")
    df = df.with_columns(
        (pl.col("_row_idx") - pl.col("_row_idx").min().over("transaction_number", "global_labor_code") + 1)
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

    df = df.with_columns(
        pl.when(
            pl.col("campaign_number").is_not_null()
            & (pl.col("campaign_number") != "")
            & ~pl.col("global_labor_code_description").fill_null("").str.starts_with(
                pl.col("campaign_number")
            )
        )
        .then(
            pl.col("campaign_number")
            + pl.lit(" - ")
            + pl.col("global_labor_code_description").fill_null("")
        )
        .otherwise(pl.col("global_labor_code_description").fill_null(""))
        .alias("_labor_description"),
    )

    result = df.select(
        (pl.col("_claim_pk") + pl.lit("-") + pl.col("global_labor_code")).alias(ClaimLaborItem.claim_labor_item_pk),
        pl.col("_claim_pk").alias(ClaimLaborItem.claim_pk),
        pl.col("vin").alias(ClaimLaborItem.vin),
        pl.lit(Customer.GM).alias(ClaimLaborItem.customer_id),
        pl.col("global_labor_code").alias(ClaimLaborItem.labor_code),
        pl.col("_labor_description").alias(ClaimLaborItem.labor_description),
        pl.lit(None).cast(pl.Float64).alias(ClaimLaborItem.labor_hours),
        pl.col("_labor_cost").alias(ClaimLaborItem.labor_cost),
        pl.lit(None).cast(pl.Float64).alias(ClaimLaborItem.cost_per_hour),
        pl.lit("USD").alias(ClaimLaborItem.currency_code),
        pl.lit(1.0).alias(ClaimLaborItem.exchange_rate_to_usd),
        pl.col("_labor_cost").alias(ClaimLaborItem.labor_cost_usd),
        pl.lit(None).cast(pl.Date).alias(ClaimLaborItem.paid_date),
        pl.lit(1.0).alias(ClaimLaborItem.technical_factor),
        pl.col("_labor_cost").alias(ClaimLaborItem.labor_cost_tf),
        pl.col("_labor_cost").alias(ClaimLaborItem.labor_cost_usd_tf),
        pl.lit(project).alias(ClaimLaborItem.project),
        pl.col("_component").alias(ClaimLaborItem.component),
    )

    return result


def _process_action_battery(df: pl.DataFrame) -> pl.DataFrame:
    """Process Action-Battery (Battery Part Replacement) into ClaimLaborItem schema."""

    df = _normalize_columns(df)

    df = df.filter(
        pl.col("vin").is_not_null()
        & pl.col("labor_operation_code").is_not_null()
        & (pl.col("labor_operation_code") != "")
    )

    df = df.with_columns(
        (
            pl.lit("GM-")
            + pl.col("vin")
            + pl.lit("-")
            + pl.col("job_card_date").cast(pl.String)
            + pl.lit("-Action-Battery")
        ).alias("_claim_pk"),
        _safe_float("total_labor_amt").alias("_labor_cost"),
    )

    result = df.select(
        (pl.col("_claim_pk") + pl.lit("-") + pl.col("labor_operation_code")).alias(ClaimLaborItem.claim_labor_item_pk),
        pl.col("_claim_pk").alias(ClaimLaborItem.claim_pk),
        pl.col("vin").alias(ClaimLaborItem.vin),
        pl.lit(Customer.GM).alias(ClaimLaborItem.customer_id),
        pl.col("labor_operation_code").alias(ClaimLaborItem.labor_code),
        pl.col("labor_operation_desc").fill_null("").alias(ClaimLaborItem.labor_description),
        pl.lit(None).cast(pl.Float64).alias(ClaimLaborItem.labor_hours),
        pl.col("_labor_cost").alias(ClaimLaborItem.labor_cost),
        pl.lit(None).cast(pl.Float64).alias(ClaimLaborItem.cost_per_hour),
        pl.lit("USD").alias(ClaimLaborItem.currency_code),
        pl.lit(1.0).alias(ClaimLaborItem.exchange_rate_to_usd),
        pl.col("_labor_cost").alias(ClaimLaborItem.labor_cost_usd),
        pl.lit(None).cast(pl.Date).alias(ClaimLaborItem.paid_date),
        pl.lit(1.0).alias(ClaimLaborItem.technical_factor),
        pl.col("_labor_cost").alias(ClaimLaborItem.labor_cost_tf),
        pl.col("_labor_cost").alias(ClaimLaborItem.labor_cost_usd_tf),
        pl.lit("BOLT").alias(ClaimLaborItem.project),
        pl.lit("Pack").alias(ClaimLaborItem.component),
    )

    return result


def _process_e101a(df: pl.DataFrame, project: str) -> pl.DataFrame:
    """Process E101A Invoice-QDAP Join into ClaimLaborItem schema.

    E101A has: labor_operation_code (QDAP lbrop), global_labor_code,
    base/other/supplemental_labor_cost, base/other/supplemental/diagnostic_labor_hours.
    No labor_vpps. TF not yet available.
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
        pl.col("vin").alias("_vin"),
        pl.col("labor_operation_code").fill_null(pl.lit("")).alias("_lbrop"),
        pl.col("labor_operation_desc").fill_null(pl.lit("")).alias("_lbrop_desc"),
        pl.col("global_labor_code").fill_null(pl.lit("")).alias("_glc"),
        pl.col("global_labor_code_desc").fill_null(pl.lit("")).alias("_glc_desc"),
        # Hours
        _safe_float("base_labor_hours").alias("_base_h"),
        _safe_float("supplemental_labor_hours").alias("_suppl_h"),
        _safe_float("other_labor_hours").alias("_other_h"),
        _safe_float("diagnostic_labor_hours").alias("_diag_h"),
        # Costs
        _safe_float("base_labor_cost").alias("_base_c"),
        _safe_float("supplemental_labor_cost").alias("_suppl_c"),
        _safe_float("other_labor_cost").alias("_other_c"),
    )

    # Total hours and cost (excl diagnostic for cost)
    df = df.with_columns(
        (pl.col("_base_h").fill_null(0) + pl.col("_suppl_h").fill_null(0) + pl.col("_other_h").fill_null(0)).alias("_labor_hours"),
        (pl.col("_base_c").fill_null(0) + pl.col("_suppl_c").fill_null(0) + pl.col("_other_c").fill_null(0)).alias("_labor_cost"),
    )
    df = df.with_columns(
        pl.when(pl.col("_labor_hours") > 0).then(pl.col("_labor_hours")).otherwise(None).alias("_labor_hours"),
        pl.when(pl.col("_labor_cost") > 0).then(pl.col("_labor_cost")).otherwise(None).alias("_labor_cost"),
    )
    df = df.with_columns(
        pl.when(pl.col("_labor_hours").is_not_null() & (pl.col("_labor_hours") > 0))
        .then(pl.col("_labor_cost") / pl.col("_labor_hours"))
        .otherwise(None)
        .alias("_cost_per_hour"),
    )

    # labor_code: glc / lbrop
    df = df.with_columns(
        (pl.col("_glc") + pl.lit(" / ") + pl.col("_lbrop")).alias("_labor_code"),
        (pl.col("_glc_desc") + pl.lit(" / ") + pl.col("_lbrop_desc")).alias("_labor_description"),
    )

    result = df.select(
        (pl.col("_claim_pk") + pl.lit("-") + pl.col("_lbrop")).alias(ClaimLaborItem.claim_labor_item_pk),
        pl.col("_claim_pk").alias(ClaimLaborItem.claim_pk),
        pl.col("_vin").alias(ClaimLaborItem.vin),
        pl.lit(Customer.GM).alias(ClaimLaborItem.customer_id),
        pl.col("_labor_code").alias(ClaimLaborItem.labor_code),
        pl.col("_labor_description").alias(ClaimLaborItem.labor_description),
        pl.col("_labor_hours").alias(ClaimLaborItem.labor_hours),
        pl.col("_labor_cost").alias(ClaimLaborItem.labor_cost),
        pl.col("_cost_per_hour").alias(ClaimLaborItem.cost_per_hour),
        pl.lit("USD").alias(ClaimLaborItem.currency_code),
        pl.lit(1.0).alias(ClaimLaborItem.exchange_rate_to_usd),
        pl.col("_labor_cost").alias(ClaimLaborItem.labor_cost_usd),
        pl.lit(None).cast(pl.Date).alias(ClaimLaborItem.paid_date),
        pl.lit(None).cast(pl.Float64).alias(ClaimLaborItem.technical_factor),  # TF 미정
        pl.col("_labor_cost").alias(ClaimLaborItem.labor_cost_tf),  # TF=100%
        pl.col("_labor_cost").alias(ClaimLaborItem.labor_cost_usd_tf),
        pl.lit(project).alias(ClaimLaborItem.project),
        pl.lit(None).cast(pl.Utf8).alias(ClaimLaborItem.component),  # Component 미정
    )

    return result


@transform.using(
    output_dataset=Output("ri.foundry.main.dataset.1ed42ee2-8e5a-44b9-b14c-7c60f831f981", checks=ClaimLaborItem.checks()),
    bolt_source=Input("ri.foundry.main.dataset.59379cf6-d8fa-4faf-9bb9-d777d75df815"),  # Bolt Invoice-QDAP Join
    vitm_source=Input("ri.foundry.main.dataset.a8b4f52c-9124-4d65-80e6-f8250d8c3fd7"),  # VITM Invoice-QDAP Join
    bolt_dealer=Input("ri.foundry.main.dataset.21a6149e-291a-453d-bd5b-f03360d6d38f"),
    bolt_battery=Input("ri.foundry.main.dataset.86e92046-9448-4a98-a4dd-9b0fd892b3c7"),
    e101a_source=Input("ri.foundry.main.dataset.28fcc50d-a31d-4c4a-9fa2-446c7e62ab57"),
)
def compute(output_dataset, bolt_source, vitm_source, bolt_dealer, bolt_battery, e101a_source):
    bolt_df = _process_source(bolt_source.polars(), project="BOLT")
    vitm_df = _process_source(vitm_source.polars(), project="VITM")
    dealer_df = _process_action_dealer(bolt_dealer.polars(), project="BOLT")
    battery_df = _process_action_battery(bolt_battery.polars())
    e101a_df = _process_e101a(e101a_source.polars(), project="E101A")

    result = pl.concat([bolt_df, vitm_df, dealer_df, battery_df, e101a_df], how="diagonal")
    result = result.unique(subset=[ClaimLaborItem.claim_labor_item_pk], keep="first")
    output_dataset.write_table(result)
