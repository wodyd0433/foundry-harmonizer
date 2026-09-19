"""PSA original courtesy days/cost only. Never read corrected_* fields."""
import polars as pl
from transforms.api import Input, Output, transform

from myproject.common.mobility import attach_claim_context, finish_mobility_items
from myproject.schemas.claim_mobility_item import ClaimMobilityItem

CUSTOMER = "PSA"
SOURCE_COLS = ["vin", "claim_id", "claim_type", "project", "courtesy_cost",
               "nb_days_courtesy_veh", "applicable_tf", "accounting_date"]


@transform.using(
    source=Input("ri.foundry.main.dataset.c067f526-567a-4ef9-b8fd-b7cc9197213f"),
    claims=Input("ri.foundry.main.dataset.2a81761b-38d7-4f71-9a7c-c2a778bc8d9d"),
    rates=Input("ri.foundry.main.dataset.c62eac99-b031-47ec-b709-abd6fa27b66f"),
    output=Output("ri.foundry.main.dataset.67e09737-e00c-43ef-977f-a3bfe5054cc3", checks=ClaimMobilityItem.checks()),
)
def compute(ctx, source, claims, rates, output):
    result = build_mobility_items(source.polars().select(SOURCE_COLS), claims.polars(), rates.polars())
    if result.is_empty():
        ctx.abort_job()
    output.write_table(result)


def build_mobility_items(df, claims, rates):
    df = df.select(SOURCE_COLS).with_columns(
        pl.col("courtesy_cost").cast(pl.Float64, strict=False).alias("mobility_cost"),
        pl.col("nb_days_courtesy_veh").cast(pl.Float64, strict=False).alias("mobility_days"),
        pl.col("applicable_tf").cast(pl.Float64, strict=False).alias("technical_factor"),
        pl.col("accounting_date").str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False).alias("_paid_date"),
        pl.concat_str([pl.lit(CUSTOMER), pl.col("vin"), pl.col("claim_id"), pl.col("claim_type")], separator="-").alias("claim_pk"),
    ).filter((pl.col("mobility_cost").fill_null(0) != 0) | (pl.col("mobility_days").fill_null(0) > 0))
    # One claim summary. Exact duplicates may be removed; conflicting summaries fail.
    df = df.unique()
    if df["claim_pk"].n_unique() != df.height:
        raise ValueError("Conflicting PSA original courtesy summaries for a claim")
    df = attach_claim_context(df.rename({"vin": "_source_vin", "project": "_source_project"}), claims, CUSTOMER)
    df = df.with_columns(
        pl.coalesce("vin", "_source_vin").alias("vin"),
        pl.coalesce("project", "_source_project").alias("project"),
        pl.lit("REPLACEMENT_VEHICLE").alias("mobility_type"),
        pl.lit("REPORTED").alias("mobility_days_basis"),
        pl.lit("EUR").alias("currency_code"),
    )
    fx = rates.select(pl.col("date").alias("_fx_date"), pl.col("EUR_USD").alias("exchange_rate_to_usd")).drop_nulls().sort("_fx_date")
    dated = df.filter(pl.col("_paid_date").is_not_null()).sort("_paid_date").join_asof(fx, left_on="_paid_date", right_on="_fx_date", strategy="backward")
    undated = df.filter(pl.col("_paid_date").is_null()).with_columns(pl.lit(None, dtype=pl.Float64).alias("exchange_rate_to_usd"), pl.lit(None, dtype=pl.Date).alias("_fx_date"))
    return finish_mobility_items(pl.concat([dated, undated], how="diagonal_relaxed"))
