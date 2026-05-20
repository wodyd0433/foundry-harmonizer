"""HKMC Claim Part Item harmonization.

Extracts part-level line items from HKMC intermediate claims
to produce the common ClaimPartItem schema.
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
    hkmc_intermediate=Input("ri.foundry.main.dataset.3cc69160-e246-453d-bc38-835ad842fb0f"),
    exchange_rate=Input("ri.foundry.main.dataset.c62eac99-b031-47ec-b709-abd6fa27b66f"),
)
def compute(
    output_dataset: LightweightOutput,
    hkmc_intermediate: LightweightInput,
    exchange_rate: LightweightInput,
):
    df = hkmc_intermediate.polars()
    fx = exchange_rate.polars()

    # Create helper column for PK generation (null VIN → "Null" string); original vin stays unchanged
    df = df.with_columns(
        pl.col("vin").fill_null("Null").replace("", "Null").alias("_vin_for_pk"),
    )

    # Replace null part_number with "Null" string to prevent PK from being null
    df = df.with_columns(
        pl.col("part_number").fill_null("Null").alias("part_number"),
    )
    # Filter: only rows with a part_number
    df = df.filter(pl.col("part_number") != "")

    # Cast cost column to Float64 (intermediate outputs Long)
    df = df.with_columns(
        pl.col("part_cost").cast(pl.Float64),
    )

    # Prepare exchange rate
    fx = (
        fx.select(
            pl.col("date").alias("_fx_date"),
            (pl.col("KRW_USD_1000") / 1000.0).alias("_fx_rate"),
        )
        .sort("_fx_date")
        .drop_nulls(subset=["_fx_date", "_fx_rate"])
    )

    # Add customer_id and generate claim_pk
    df = df.with_columns(
        pl.lit(Customer.HKMC).alias("customer_id"),
    )
    df = df.with_columns(
        generate_claim_pk("customer_id", "_vin_for_pk", "claim_id").alias(ClaimPartItem.claim_pk),
    )

    # Generate _group_idx: sequential index per (vin, claim_id, part_number) group (FCA pattern)
    df = df.with_columns(
        pl.lit(1).cum_sum().over("_vin_for_pk", "claim_id", "part_number").cast(pl.Utf8).alias("_group_idx"),
    )

    # Generate claim_part_item_pk (claim_pk + part_number + group_idx)
    df = df.with_columns(
        (
            pl.col(ClaimPartItem.claim_pk)
            + pl.lit("-P-")
            + pl.col("part_number")
            + pl.lit("-")
            + pl.col("_group_idx")
        ).alias(ClaimPartItem.claim_part_item_pk),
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

    # Compute costs
    df = df.with_columns(
        (pl.col("part_cost") * pl.col("_fx_rate")).alias(ClaimPartItem.part_cost_usd),
        (pl.col("part_cost") * pl.col("_tf")).alias(ClaimPartItem.part_cost_tf),
        (pl.col("part_cost") * pl.col("_tf") * pl.col("_fx_rate")).alias(ClaimPartItem.part_cost_usd_tf),
    )

    # Final select
    result = df.select(
        pl.col(ClaimPartItem.claim_part_item_pk),
        pl.col(ClaimPartItem.claim_pk),
        pl.col("vin").alias(ClaimPartItem.vin),
        pl.col("customer_id").alias(ClaimPartItem.customer_id),
        pl.col("part_number").alias(ClaimPartItem.part_number),
        pl.col("part_description").alias(ClaimPartItem.part_description),
        pl.lit(None).cast(pl.Int64).alias(ClaimPartItem.quantity),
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
