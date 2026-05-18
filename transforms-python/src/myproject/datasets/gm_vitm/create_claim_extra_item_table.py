"""GM VITM Claim Extra Item — Build extra cost table by category from VITM Warranty Invoice Processed."""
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


def _safe_float(col_name: str) -> pl.Expr:
    return (
        pl.when(pl.col(col_name).is_null() | (pl.col(col_name) == ""))
        .then(None)
        .otherwise(pl.col(col_name))
        .cast(pl.Float64, strict=False)
    )


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/GM/Field General/Harmonized/GM VITM Claim Extra Item",
        checks=ClaimExtraItem.checks(),
    ),
    source=Input("ri.foundry.main.dataset.2dd49e84-f5b1-40ae-ae10-c1ad231c51c8"),
)
def compute(output_dataset, source):
    df = source.polars()

    # Prepare common columns
    df = df.with_columns(
        (pl.lit("GM-") + pl.col("bill_number") + pl.lit("-") + pl.col("Transaction_Id")).alias("_claim_pk"),
        _safe_float("Technical_Factor_pct").alias("_tf_pct"),
        pl.col("Labor_VPPS").fill_null(pl.lit("UNKNOWN")).alias("_vpps"),
    )
    df = df.with_columns(
        (pl.col("_tf_pct") / 100.0).alias("_tf"),
        pl.when(pl.col("_vpps") == "847.01.02").then(pl.lit("PBIH"))
        .when(pl.col("_vpps") == "847.01").then(pl.lit("VIM"))
        .when(pl.col("_vpps") == "131.01.01").then(pl.lit("BECM"))
        .when(pl.col("_vpps") == "133").then(pl.lit("SPC"))
        .when(pl.col("_vpps") == "846.01").then(pl.lit("Pack"))
        .when(pl.col("_vpps") == "846.01.01").then(pl.lit("Module"))
        .when(pl.col("_vpps") == "846.03").then(pl.lit("BDU"))
        .otherwise(pl.lit("Other"))
        .alias("_component"),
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
        pl.lit("VITM").alias(ClaimExtraItem.project),
        pl.col("_component").alias(ClaimExtraItem.component),
    )

    output_dataset.write_table(result)
