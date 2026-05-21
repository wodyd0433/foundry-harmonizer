"""GM Claim Extra Item — Unified extra cost table from BOLT + VITM invoices."""
import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.claim_extra_item import ClaimExtraItem
from ...schemas.customer import Customer


_OUTPUT_RID = "ri.foundry.main.dataset.a7a7914c-7dd2-4c39-b379-a84e00888a76"

_BOLT_SOURCE_RID = "ri.foundry.main.dataset.4cd837f2-3c0e-4441-95ed-645ecb948705"
_VITM_SOURCE_RID = "ri.foundry.main.dataset.2dd49e84-f5b1-40ae-ae10-c1ad231c51c8"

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
        (pl.lit("GM-") + pl.col("bill_number") + pl.lit("-") + pl.col("Transaction_Id")).alias("_claim_pk"),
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


@transform.using(
    output_dataset=Output(_OUTPUT_RID, checks=ClaimExtraItem.checks()),
    bolt_source=Input(_BOLT_SOURCE_RID),
    vitm_source=Input(_VITM_SOURCE_RID),
)
def compute(output_dataset, bolt_source, vitm_source):
    bolt_df = _process_source(bolt_source.polars(), project="BOLT")
    vitm_df = _process_source(vitm_source.polars(), project="VITM")

    result = pl.concat([bolt_df, vitm_df])
    output_dataset.write_table(result)
