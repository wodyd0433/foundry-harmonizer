"""HKMC Claim Labor Item harmonization.

Extracts labor-level line items from HKMC intermediate claims
to produce the common ClaimLaborItem schema.
"""
from transforms.api import transform, Input, Output, LightweightInput, LightweightOutput
import polars as pl

from ...schemas.customer import Customer
from ...schemas.claim_labor_item import ClaimLaborItem
from ..fca.utils import generate_claim_pk


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.0bee6a53-46f8-4bfd-93f0-68c58f0cfdeb",
        checks=ClaimLaborItem.checks(),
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

    # Filter: only rows with a labor_code (replace null with "Null" string to prevent PK from being null)
    df = df.with_columns(
        pl.col("labor_code").fill_null("Null").alias("labor_code"),
    )
    df = df.filter(pl.col("labor_code") != "")

    # Cast cost column to Float64 (intermediate outputs Long)
    df = df.with_columns(
        pl.col("labor_cost").cast(pl.Float64),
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
        generate_claim_pk("customer_id", "_vin_for_pk", "claim_id").alias(ClaimLaborItem.claim_pk),
    )

    # Generate _group_idx: sequential index per (vin, claim_id, labor_code) group (FCA pattern)
    df = df.with_columns(
        pl.lit(1).cum_sum().over("_vin_for_pk", "claim_id", "labor_code").cast(pl.Utf8).alias("_group_idx"),
    )

    # Generate claim_labor_item_pk (claim_pk + labor_code + group_idx)
    df = df.with_columns(
        (
            pl.col(ClaimLaborItem.claim_pk)
            + pl.lit("-L-")
            + pl.col("labor_code")
            + pl.lit("-")
            + pl.col("_group_idx")
        ).alias(ClaimLaborItem.claim_labor_item_pk),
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
        (pl.col("labor_cost") * pl.col("_fx_rate")).alias(ClaimLaborItem.labor_cost_usd),
        (pl.col("labor_cost") * pl.col("_tf")).alias(ClaimLaborItem.labor_cost_tf),
        (pl.col("labor_cost") * pl.col("_tf") * pl.col("_fx_rate")).alias(ClaimLaborItem.labor_cost_usd_tf),
    )

    # Final select
    result = df.select(
        pl.col(ClaimLaborItem.claim_labor_item_pk),
        pl.col(ClaimLaborItem.claim_pk),
        pl.col("vin").alias(ClaimLaborItem.vin),
        pl.col("customer_id").alias(ClaimLaborItem.customer_id),
        pl.col("labor_code").alias(ClaimLaborItem.labor_code),
        pl.lit(None).cast(pl.Utf8).alias(ClaimLaborItem.labor_description),
        pl.lit(None).cast(pl.Float64).alias(ClaimLaborItem.labor_hours),
        pl.col("labor_cost").alias(ClaimLaborItem.labor_cost),
        pl.lit(None).cast(pl.Float64).alias(ClaimLaborItem.cost_per_hour),
        pl.col("currency_code").alias(ClaimLaborItem.currency_code),
        pl.col("_fx_rate").alias(ClaimLaborItem.exchange_rate_to_usd),
        pl.col(ClaimLaborItem.labor_cost_usd),
        pl.lit(None).cast(pl.Date).alias(ClaimLaborItem.paid_date),
        pl.col("_tf").alias(ClaimLaborItem.technical_factor),
        pl.col(ClaimLaborItem.labor_cost_tf),
        pl.col(ClaimLaborItem.labor_cost_usd_tf),
        pl.col("project").alias(ClaimLaborItem.project),
        pl.lit("Pack").alias(ClaimLaborItem.component),
    )

    output_dataset.write_table(result)
