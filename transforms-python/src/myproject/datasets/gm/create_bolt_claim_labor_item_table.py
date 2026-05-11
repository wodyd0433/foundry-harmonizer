"""GM Bolt Claim Labor Item — Build labor-level table by category from Bolt Processed Verbatim."""
import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.claim_labor_item import ClaimLaborItem
from ...schemas.customer import Customer


# Labor categories: (hours_col, cost_col, category_label)
_LABOR_CATEGORIES = [
    ("Base_Labor_Hours", "Base_Labor_Cost_USD", "BASE"),
    ("Diagnostic_Labor_Hours", None, "DIAGNOSTIC"),
    ("Other_Labor_Hours", "Other_Labor_Cost_USD", "OTHER"),
    ("Supplemental_Labor_Hours", "Supplemental_Labor_Cost_USD", "SUPPLEMENTAL"),
]


def _safe_float(col_name: str) -> pl.Expr:
    return (
        pl.when(pl.col(col_name).is_null() | (pl.col(col_name) == ""))
        .then(None)
        .otherwise(pl.col(col_name))
        .cast(pl.Float64, strict=False)
    )


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.f0ee9e43-31ff-4ac3-8e13-1379423a03a0",
        checks=ClaimLaborItem.checks(),
    ),
    source=Input("ri.foundry.main.dataset.4cd837f2-3c0e-4441-95ed-645ecb948705"),
)
def compute(output_dataset, source):
    df = source.polars()

    # Prepare common columns
    df = df.with_columns(
        (pl.col("bill_number") + pl.lit("-") + pl.col("Transaction_Id")).alias("_claim_pk"),
        _safe_float("Technical_Factor_pct").alias("_tf_pct"),
    )
    df = df.with_columns((pl.col("_tf_pct") / 100.0).alias("_tf"))

    frames = []
    for hours_col, cost_col, category in _LABOR_CATEGORIES:
        hours_expr = _safe_float(hours_col)
        cost_expr = _safe_float(cost_col) if cost_col else pl.lit(None).cast(pl.Float64)

        cat = (
            df.with_columns(
                hours_expr.alias("_hours"),
                cost_expr.alias("_cost"),
            )
            .filter(pl.col("_hours").is_not_null() & (pl.col("_hours") > 0))
            .select(
                pl.col("_claim_pk"),
                pl.col("VIN").alias("vin"),
                (pl.col("Labor_VPPS").fill_null(pl.lit("UNKNOWN")) + pl.lit("-") + pl.lit(category))
                .alias("_labor_code"),
                (
                    pl.col("Labor_VPPS_Desc").fill_null(pl.lit(""))
                    + pl.lit(" (") + pl.lit(category.capitalize()) + pl.lit(")")
                ).alias("_labor_description"),
                pl.col("_hours"),
                pl.col("_cost"),
                pl.col("_tf"),
            )
        )
        frames.append(cat)

    stacked = pl.concat(frames, how="vertical")

    # Compute cost_per_hour (null when cost is null, e.g. DIAGNOSTIC)
    stacked = stacked.with_columns(
        pl.when(pl.col("_cost").is_not_null() & (pl.col("_hours") > 0))
        .then(pl.col("_cost") / pl.col("_hours"))
        .otherwise(None)
        .alias("_cost_per_hour"),
    )

    result = stacked.select(
        pl.concat_str(
            [pl.lit(Customer.GM), pl.col("_claim_pk"), pl.col("_labor_code")],
            separator="-",
        ).alias(ClaimLaborItem.claim_labor_item_pk),
        pl.col("_claim_pk").alias(ClaimLaborItem.claim_pk),
        pl.col("vin").alias(ClaimLaborItem.vin),
        pl.lit(Customer.GM).alias(ClaimLaborItem.customer_id),
        pl.col("_labor_code").alias(ClaimLaborItem.labor_code),
        pl.col("_labor_description").alias(ClaimLaborItem.labor_description),
        pl.col("_hours").alias(ClaimLaborItem.labor_hours),
        pl.col("_cost").alias(ClaimLaborItem.labor_cost),
        pl.col("_cost_per_hour").alias(ClaimLaborItem.cost_per_hour),
        pl.lit("USD").alias(ClaimLaborItem.currency_code),
        pl.lit(1.0).alias(ClaimLaborItem.exchange_rate_to_usd),
        pl.col("_cost").alias(ClaimLaborItem.labor_cost_usd),
        pl.lit(None).cast(pl.Date).alias(ClaimLaborItem.paid_date),
        pl.col("_tf").alias(ClaimLaborItem.technical_factor),
        (pl.col("_cost") * pl.col("_tf")).alias(ClaimLaborItem.labor_cost_tf),
        (pl.col("_cost") * pl.col("_tf")).alias(ClaimLaborItem.labor_cost_usd_tf),
        pl.lit("Field General").alias(ClaimLaborItem.project),
    )

    output_dataset.write_table(result)
