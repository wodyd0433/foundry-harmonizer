"""GM Claim Extra Item — Unified extra cost table from BOLT + VITM invoices."""
import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.claim_extra_item import ClaimExtraItem
from ...schemas.customer import Customer




# Extra cost categories: (column, code, description)
_EXTRA_CATEGORIES = [
    ("Misc_Cost_USD", "MISC", "Miscellaneous Cost"),
    ("Towing_Cost_USD", "TOWING", "Towing Cost"),
    ("Alt_Transportation_Cost_USD", "ALT_TRANSPORT", "Alternate Transportation Cost"),
    ("Admin_Cost_USD", "ADMIN", "Administrative Cost"),
    ("Tax_Cost_USD", "TAX", "Tax Cost"),
]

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


def _safe_float(col_name: str) -> pl.Expr:
    return (
        pl.when(pl.col(col_name).is_null() | (pl.col(col_name) == ""))
        .then(None)
        .otherwise(pl.col(col_name))
        .cast(pl.Float64, strict=False)
    )


def _build_component_expr() -> pl.Expr:
    """Build component mapping expression from _COMPONENT_MAP."""
    expr = pl.lit("Other")
    for vpps, component in reversed(list(_COMPONENT_MAP.items())):
        expr = pl.when(pl.col("_vpps") == vpps).then(pl.lit(component)).otherwise(expr)
    return expr.alias("_component")


def _process_source(df: pl.DataFrame, project: str) -> pl.DataFrame:
    """Process a single source into ClaimExtraItem schema."""

    # Prepare common columns
    df = df.with_columns(
        (pl.lit("GM-") + pl.col("bill_number") + pl.lit("-") + pl.col("Transaction_Id") + pl.lit("-General")).alias("_claim_pk"),
        _safe_float("Technical_Factor_pct").alias("_tf_pct"),
        pl.col("Labor_VPPS").fill_null(pl.lit("UNKNOWN")).alias("_vpps"),
    )
    df = df.with_columns(
        (pl.col("_tf_pct") / 100.0).alias("_tf"),
        _build_component_expr(),
    )

    frames = []
    for cost_col, code, description in _EXTRA_CATEGORIES:
        cat = (
            df.with_columns(_safe_float(cost_col).alias("_extra_cost"))
            .filter(pl.col("_extra_cost").is_not_null() & (pl.col("_extra_cost") > 0))
            .select(
                pl.col("_claim_pk"),
                pl.col("VIN").alias("vin"),
                pl.lit(code).alias("_extra_code"),
                pl.lit(description).alias("_extra_description"),
                pl.col("_extra_cost"),
                pl.col("_tf"),
                pl.col("_component"),
            )
        )
        frames.append(cat)

    stacked = pl.concat(frames, how="vertical")

    result = stacked.select(
        pl.concat_str(
            [pl.col("_claim_pk"), pl.col("_extra_code")],
            separator="-",
        ).alias(ClaimExtraItem.claim_extra_item_pk),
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


# Action Battery extra cost categories: (column, code, description)
_ACTION_BATTERY_EXTRA_CATEGORIES = [
    ("freight", "FREIGHT", "Freight / Shipping Cost"),
    ("processing_fee", "PROCESSING_FEE", "Processing Fee"),
    ("middle_east_tax", "TAX", "Tax Cost"),
]


def _process_action_battery(df: pl.DataFrame, project: str) -> pl.DataFrame:
    """Process Action Battery Part Replacement into ClaimExtraItem schema.

    Mapping:
    - freight → FREIGHT (battery shipment / delivery cost)
    - processing_fee → PROCESSING_FEE (customs / handling fee)
    - middle_east_tax → TAX (IPC Middle East regional tax)
    """
    # VIN null 제거
    df = df.filter(pl.col("vin").is_not_null())

    # Deduplicate: same VIN + job_card_date can have multiple labor operations
    # but freight/processing_fee are claim-level costs (identical across rows)
    df = df.unique(subset=["vin", "job_card_date"])

    # claim_pk 생성 (WarrantyClaim 테이블과 동일한 PK 규칙)
    df = df.with_columns(
        (
            pl.lit("GM-")
            + pl.col("vin")
            + pl.lit("-")
            + pl.when(pl.col("job_card_date").is_null() | (pl.col("job_card_date") == ""))
            .then(pl.lit(""))
            .otherwise(pl.col("job_card_date").str.slice(0, 10))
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
        pl.concat_str(
            [pl.col("_claim_pk"), pl.col("_extra_code")],
            separator="-",
        ).alias(ClaimExtraItem.claim_extra_item_pk),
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


# Action Dealer extra cost categories: (column, code, description)
_ACTION_DEALER_EXTRA_CATEGORIES = [
    ("misc_cost", "MISC", "Miscellaneous Cost"),
    ("towing_cost", "TOWING", "Towing Cost"),
    ("alt_transportation_cost", "ALT_TRANSPORT", "Alternate Transportation Cost"),
    ("admin_cost", "ADMIN", "Administrative Cost"),
]


def _process_action_dealer_extra(df: pl.DataFrame, project: str) -> pl.DataFrame:
    """Process Action-Dealer (Exhibit D) into ClaimExtraItem schema.

    Mapping (same codes as General):
    - misc_cost → MISC
    - towing_cost → TOWING
    - alt_transportation_cost → ALT_TRANSPORT
    - admin_cost → ADMIN
    """
    # VIN null 제거
    df = df.filter(pl.col("vin").is_not_null())

    # claim_pk (matches WarrantyClaim PK)
    df = df.with_columns(
        (
            pl.lit("GM-")
            + pl.col("transaction_id").fill_null(pl.lit("UNKNOWN"))
            + pl.lit("-Action-Dealer")
        ).alias("_claim_pk"),
    )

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
        pl.concat_str(
            [pl.col("_claim_pk"), pl.col("_extra_code")],
            separator="-",
        ).alias(ClaimExtraItem.claim_extra_item_pk),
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


@transform.using(
    output_dataset=Output("ri.foundry.main.dataset.a7a7914c-7dd2-4c39-b379-a84e00888a76", checks=ClaimExtraItem.checks()),
    bolt_source=Input("ri.foundry.main.dataset.4cd837f2-3c0e-4441-95ed-645ecb948705"),
    vitm_source=Input("ri.foundry.main.dataset.2dd49e84-f5b1-40ae-ae10-c1ad231c51c8"),
    bolt_battery=Input("ri.foundry.main.dataset.86e92046-9448-4a98-a4dd-9b0fd892b3c7"),
    bolt_dealer=Input("ri.foundry.main.dataset.21a6149e-291a-453d-bd5b-f03360d6d38f"),
)
def compute(output_dataset, bolt_source, vitm_source, bolt_battery, bolt_dealer):
    bolt_df = _process_source(bolt_source.polars(), project="BOLT")
    vitm_df = _process_source(vitm_source.polars(), project="VITM")
    battery_df = _process_action_battery(bolt_battery.polars(), project="BOLT")
    dealer_df = _process_action_dealer_extra(bolt_dealer.polars(), project="BOLT")

    result = pl.concat([bolt_df, vitm_df, battery_df, dealer_df], how="diagonal")
    output_dataset.write_table(result)
