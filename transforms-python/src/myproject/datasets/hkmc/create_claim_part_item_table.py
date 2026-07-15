"""HKMC Claim Part Item harmonization.

Extracts part-level line items from HKMC intermediate claims
to produce the common ClaimPartItem schema.

HQ and WA are processed separately then unioned:
  - HQ: all rows (title_index="H"), each row = one claim with part info
  - WA: only "D" rows (detail line items with actual part_number)
"""
from transforms.api import transform, Input, Output, LightweightInput, LightweightOutput
import polars as pl

from ...schemas.customer import Customer
from ...schemas.claim_part_item import ClaimPartItem
from ..fca.utils import generate_claim_pk


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.a6394396-ee6b-4df9-862a-5f15d50067bc",
        checks=ClaimPartItem.checks(),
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

    # ===== Prepare exchange rate (multi-currency: KRW + EUR) =====
    fx = (
        fx.select(
            pl.col("date").alias("_fx_date"),
            (pl.col("KRW_USD_1000") / 1000.0).alias("_fx_krw_usd"),
            pl.col("EUR_USD").alias("_fx_eur_usd"),
        )
        .sort("_fx_date")
        .drop_nulls(subset=["_fx_date"])
    )

    # ===== Split HQ and WA =====
    hq = df.filter(pl.col("claim_id").str.starts_with("HQ_"))
    wa = df.filter(
        (pl.col("title_index") == "D") & pl.col("claim_id").str.starts_with("WA_")
    )

    # ===== Filter: only rows with actual part_number =====
    hq = hq.filter(pl.col("part_number").is_not_null() & (pl.col("part_number") != ""))
    wa = wa.filter(pl.col("part_number").is_not_null() & (pl.col("part_number") != ""))

    # Deduplicate exact duplicate rows (source data quality)
    wa = wa.unique()

    # ===== Union HQ + WA =====
    parts = pl.concat([hq, wa])

    # ===== Common processing (FCA pattern) =====
    parts = parts.with_columns(
        pl.col("vin").fill_null("Null").replace("", "Null").alias("_vin_for_pk"),
        pl.lit(Customer.HKMC).alias("customer_id"),
        pl.col("part_cost").cast(pl.Float64),
    )

    # Generate claim_pk
    parts = parts.with_columns(
        generate_claim_pk("customer_id", "_vin_for_pk", "claim_id").alias(ClaimPartItem.claim_pk),
    )

    # Generate _group_idx using cum_count (FCA pattern)
    parts = parts.with_columns(
        pl.cum_count("part_number").over("_vin_for_pk", "claim_id", "part_number").alias("_group_idx"),
    )

    # Generate claim_part_item_pk (FCA pattern: claim_pk + part_number + group_idx)
    parts = parts.with_columns(
        (
            pl.col(ClaimPartItem.claim_pk)
            + pl.lit("-P-")
            + pl.col("part_number").fill_null("UNKNOWN")
            + pl.lit("-")
            + pl.col("_group_idx").cast(pl.Utf8)
        ).alias(ClaimPartItem.claim_part_item_pk),
    )

    # Technical factor
    parts = parts.with_columns(
        (pl.col("technical_factor") / 100.0).alias("_tf"),
    )

    # Join exchange rate (asof on invoice_date)
    parts = parts.sort("invoice_date")
    parts = parts.join_asof(
        fx,
        left_on="invoice_date",
        right_on="_fx_date",
        strategy="backward",
    )

    # Select FX rate based on currency_code
    parts = parts.with_columns(
        pl.when(pl.col("currency_code") == "EUR")
        .then(pl.col("_fx_eur_usd"))
        .otherwise(pl.col("_fx_krw_usd"))
        .alias("_fx_rate"),
    )

    # Compute costs
    parts = parts.with_columns(
        (pl.col("part_cost") * pl.col("_fx_rate")).alias(ClaimPartItem.part_cost_usd),
        (pl.col("part_cost") * pl.col("_tf")).alias(ClaimPartItem.part_cost_tf),
        (pl.col("part_cost") * pl.col("_tf") * pl.col("_fx_rate")).alias(ClaimPartItem.part_cost_usd_tf),
    )

    # Final select
    result = parts.select(
        pl.col(ClaimPartItem.claim_part_item_pk),
        pl.col(ClaimPartItem.claim_pk),
        pl.col("vin").alias(ClaimPartItem.vin),
        pl.col("customer_id").alias(ClaimPartItem.customer_id),
        pl.col("part_number").alias(ClaimPartItem.part_number),
        pl.col("part_description").alias(ClaimPartItem.part_description),
        pl.col("quantity").cast(pl.Int64).alias(ClaimPartItem.quantity),
        pl.col("part_cost").alias(ClaimPartItem.part_cost),
        pl.col("currency_code").alias(ClaimPartItem.currency_code),
        pl.col("_fx_rate").alias(ClaimPartItem.exchange_rate_to_usd),
        pl.col(ClaimPartItem.part_cost_usd),
        pl.lit(None).cast(pl.Date).alias(ClaimPartItem.paid_date),
        pl.col("_tf").alias(ClaimPartItem.technical_factor),
        pl.col(ClaimPartItem.part_cost_tf),
        pl.col(ClaimPartItem.part_cost_usd_tf),
        pl.col("project").alias(ClaimPartItem.project),
        pl.lit("Pack").alias(ClaimPartItem.component),
    )

    output_dataset.write_table(result)
