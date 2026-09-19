"""FCA RU/DT/WS loaner LOP evidence; reuse existing invoice-aware identities."""
import polars as pl
from transforms.api import Input, Output, transform

from myproject.common.mobility import attach_claim_context, claim_context, finish_mobility_items
from myproject.schemas.claim_mobility_item import ClaimMobilityItem

CUSTOMER = "FCA"
CLASS_BY_LOP = {"85LOAN00": "UNSPECIFIED", "95400041": "UNSPECIFIED",
                "95400141": "STANDARD_LINE", "95400142": "HIGH_LINE", "95400140": "COMPETITIVE"}
TAXI_CODE = "95420043"
SOURCE_COLS = ["claim_extra_item_pk", "claim_pk", "vin", "project", "extra_code",
               "extra_cost", "currency_code", "exchange_rate_to_usd", "technical_factor"]


@transform.using(
    extras=Input("ri.foundry.main.dataset.4753359a-b1d9-43c8-8962-319303e0ac5b"),
    claims=Input("ri.foundry.main.dataset.2a81761b-38d7-4f71-9a7c-c2a778bc8d9d"),
    output=Output("ri.foundry.main.dataset.d11cea74-d3c4-45f1-8a7b-8bd67d9048a0", checks=ClaimMobilityItem.checks()),
)
def compute(ctx, extras, claims, output):
    result = build_mobility_items(extras.polars().select(SOURCE_COLS), claims.polars())
    if result.is_empty():
        ctx.abort_job()
    output.write_table(result)


def build_mobility_items(df, claims):
    df = df.filter(pl.col("extra_code").is_in([*CLASS_BY_LOP, TAXI_CODE]))
    df = attach_claim_context(df.rename({"vin": "_source_vin", "project": "_source_project"}), claims, CUSTOMER)
    dates = claim_context(claims, CUSTOMER).select("claim_pk", "repair_date", "received_date")
    df = df.join(dates, on="claim_pk", how="left", validate="m:1").with_columns(
        pl.coalesce("vin", "_source_vin").alias("vin"),
        pl.coalesce("project", "_source_project").alias("project"),
        pl.when(pl.col("extra_code") == TAXI_CODE).then(pl.lit("TAXI"))
        .otherwise(pl.lit("REPLACEMENT_VEHICLE")).alias("mobility_type"),
        pl.col("extra_code").replace_strict(CLASS_BY_LOP, default=None, return_dtype=pl.String).alias("mobility_class"),
        pl.col("extra_cost").alias("mobility_cost"),
        # Do NOT represent repair dates as actual mobility start/end dates.
        pl.when(pl.col("extra_code") != TAXI_CODE)
        .then((pl.col("repair_date") - pl.col("received_date")).dt.total_days().cast(pl.Float64))
        .otherwise(None).alias("mobility_days"),
        pl.lit("DERIVED_REPAIR_PERIOD").alias("mobility_days_basis"),
    )
    # Includes zero-cost LOP records and reversals; these are evidence, not mobility counts.
    return finish_mobility_items(df, ["claim_extra_item_pk"])
