"""HKMC Claim Extra Item harmonization.

Extracts extra-cost line items from HKMC intermediate claims
to produce the common ClaimExtraItem schema.
"""
from transforms.api import transform, Input, Output, LightweightInput, LightweightOutput
import polars as pl

from ...schemas.customer import Customer
from ...schemas.claim_extra_item import ClaimExtraItem
from ..fca.utils import generate_claim_pk


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.f0e98bb6-c496-4d00-b0c0-a1daac8d55df",
        checks=ClaimExtraItem.checks(),
    ),
    hkmc_intermediate=Input("ri.foundry.main.dataset.6ff0db87-4e20-445c-86f8-0673c5e9e04a"),
    exchange_rate=Input("ri.foundry.main.dataset.c62eac99-b031-47ec-b709-abd6fa27b66f"),
)
def compute(
    output_dataset: LightweightOutput,
    hkmc_intermediate: LightweightInput,
    exchange_rate: LightweightInput,
):
    df = hkmc_intermediate.polars()
    fx = exchange_rate.polars()

    # ----- Filter: HQ rows (all "H", each row = line item) + WA "D" rows (detail line items) -----
    # Exclude WA "H" rows (summary only, would double-count)
    df = df.filter(
        (pl.col("title_index") == "D") | (pl.col("claim_id").str.starts_with("HQ_"))
    )

    # Create helper column for PK generation (null VIN → "Null" string); original vin stays unchanged
    df = df.with_columns(
        pl.col("vin").fill_null("Null").replace("", "Null").alias("_vin_for_pk"),
    )

    # Filter: only rows with extra_cost > 0
    df = df.filter(pl.col("extra_cost") > 0)

    # Cast cost column to Float64 (intermediate outputs Long)
    df = df.with_columns(
        pl.col("extra_cost").cast(pl.Float64),
    )

    # Prepare exchange rate (multi-currency: KRW + EUR)
    fx = (
        fx.select(
            pl.col("date").alias("_fx_date"),
            (pl.col("KRW_USD_1000") / 1000.0).alias("_fx_krw_usd"),
            pl.col("EUR_USD").alias("_fx_eur_usd"),
        )
        .sort("_fx_date")
        .drop_nulls(subset=["_fx_date"])
    )

    # Add customer_id and generate claim_pk
    df = df.with_columns(
        pl.lit(Customer.HKMC).alias("customer_id"),
    )
    df = df.with_columns(
        generate_claim_pk("customer_id", "_vin_for_pk", "claim_id").alias(ClaimExtraItem.claim_pk),
    )

    # Generate _group_idx: sequential index per (vin, claim_id) group (FCA pattern)
    df = df.with_columns(
        pl.lit(1).cum_sum().over("_vin_for_pk", "claim_id").cast(pl.Utf8).alias("_group_idx"),
    )

    # Generate claim_extra_item_pk (claim_pk + "E" + group_idx)
    df = df.with_columns(
        (
            pl.col(ClaimExtraItem.claim_pk)
            + pl.lit("-E-")
            + pl.col("_group_idx")
        ).alias(ClaimExtraItem.claim_extra_item_pk),
    )

    # Technical factor
    df = df.with_columns(
        (pl.col("technical_factor") / 100.0).alias("_tf"),
    )

    # Join exchange rate (asof)
    df = df.sort("invoice_date")
    df = df.join_asof(
        fx,
        left_on="invoice_date",
        right_on="_fx_date",
        strategy="backward",
    )

    # Select FX rate based on currency_code
    df = df.with_columns(
        pl.when(pl.col("currency_code") == "EUR")
        .then(pl.col("_fx_eur_usd"))
        .otherwise(pl.col("_fx_krw_usd"))
        .alias("_fx_rate"),
    )

    # Compute costs
    df = df.with_columns(
        (pl.col("extra_cost") * pl.col("_fx_rate")).alias(ClaimExtraItem.extra_cost_usd),
        (pl.col("extra_cost") * pl.col("_tf")).alias(ClaimExtraItem.extra_cost_tf),
        (pl.col("extra_cost") * pl.col("_tf") * pl.col("_fx_rate")).alias(ClaimExtraItem.extra_cost_usd_tf),
    )

    # Final select
    result = df.select(
        pl.col(ClaimExtraItem.claim_extra_item_pk),
        pl.col(ClaimExtraItem.claim_pk),
        pl.col("vin").alias(ClaimExtraItem.vin),
        pl.col("customer_id").alias(ClaimExtraItem.customer_id),
        pl.lit("OUTSOURCING").cast(pl.Utf8).alias(ClaimExtraItem.extra_code),
        pl.lit(None).cast(pl.Utf8).alias(ClaimExtraItem.extra_description),
        pl.col("extra_cost").alias(ClaimExtraItem.extra_cost),
        pl.col("currency_code").alias(ClaimExtraItem.currency_code),
        pl.col("_fx_rate").alias(ClaimExtraItem.exchange_rate_to_usd),
        pl.col(ClaimExtraItem.extra_cost_usd),
        pl.lit(None).cast(pl.Date).alias(ClaimExtraItem.paid_date),
        pl.col("_tf").alias(ClaimExtraItem.technical_factor),
        pl.col(ClaimExtraItem.extra_cost_tf),
        pl.col(ClaimExtraItem.extra_cost_usd_tf),
        pl.col("project").alias(ClaimExtraItem.project),
        pl.lit("Pack").alias(ClaimExtraItem.component),
    )

    output_dataset.write_table(result)
