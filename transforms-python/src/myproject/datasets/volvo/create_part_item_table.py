"""Volvo Claim Part Item — one row per part per claim.

EV + PHEV input: each claim may have multiple parts.
EV uses failing_part as the part key; PHEV uses fitted_part.
Group by vin+claim_number+period+project+part_key to sum material costs per part.
TF-applied costs: pre-computed at row level in union, then summed.
Currency is USD → exchange_rate_to_usd = 1.0.
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.claim_part_item import ClaimPartItem
from ._union_ev_phev import union_ev_phev


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.0ed32aba-7484-44ca-8329-8cec5f35446d",
        checks=ClaimPartItem.checks(),
    ),
    volvo_ev=Input("ri.foundry.main.dataset.d5b4aeb3-95c5-4e28-aa56-8e7e6aeb0c3e"),
    volvo_phev=Input("ri.foundry.main.dataset.2bd7cda5-ffc1-4e4e-8bf4-e7ea5e77a4cf"),
)
def compute(output_dataset: LightweightOutput, volvo_ev: LightweightInput, volvo_phev: LightweightInput):
    exchange_rate = pl.lit(1.0)

    unified = union_ev_phev(volvo_ev, volvo_phev)

    # Normalize part key/desc: EV uses failing_part, PHEV uses fitted_part
    unified = unified.with_columns(
        pl.when(pl.col("source") == "EV")
        .then(pl.col("failing_part"))
        .otherwise(pl.col("fitted_part"))
        .alias("part_key"),
        pl.when(pl.col("source") == "EV")
        .then(pl.col("failing_part_desc"))
        .otherwise(pl.col("fitted_part_desc"))
        .alias("part_desc"),
    )

    # Group by vin+claim_number+period+project+part_key: sum costs, aggregate quantity per part
    df = (
        unified
        .filter(pl.col("part_key").is_not_null() & pl.col("material_cost").is_not_null() & (pl.col("material_cost") > 0.0))
        .group_by("vin", "claim_number", "period", "project", "part_key")
        .agg(
            pl.first("part_desc"),
            pl.col("quantity").sum(),
            pl.col("material_cost").sum(),
            # Pre-computed TF cost
            pl.col("material_cost_tf").sum(),
            pl.first("currency"),
            pl.first("invoiceDate"),
            pl.first("tf"),
        )
    )

    result = (
        df
        .select(
            pl.concat_str([
                pl.lit(Customer.VOLVO + "-"),
                pl.col("vin"),
                pl.lit("-"),
                pl.col("claim_number"),
                pl.lit("-"),
                pl.col("period"),
                pl.lit("-"),
                pl.col("project").fill_null(""),
                pl.lit("-"),
                pl.col("part_key"),
            ]).alias(ClaimPartItem.claim_part_item_pk),
            pl.concat_str([
                pl.lit(Customer.VOLVO + "-"),
                pl.col("vin"),
                pl.lit("-"),
                pl.col("claim_number"),
                pl.lit("-"),
                pl.col("period"),
                pl.lit("-"),
                pl.col("project").fill_null(""),
            ]).alias(ClaimPartItem.claim_pk),
            pl.col("vin").alias(ClaimPartItem.vin),
            pl.lit(Customer.VOLVO).alias(ClaimPartItem.customer_id),
            pl.col("part_key").alias(ClaimPartItem.part_number),
            pl.col("part_desc").alias(ClaimPartItem.part_description),
            pl.col("quantity").cast(pl.Int64).alias(ClaimPartItem.quantity),
            pl.col("material_cost").alias(ClaimPartItem.part_cost),
            pl.col("currency").alias(ClaimPartItem.currency_code),
            exchange_rate.alias(ClaimPartItem.exchange_rate_to_usd),
            (pl.col("material_cost") * exchange_rate).alias(ClaimPartItem.part_cost_usd),
            pl.col("invoiceDate").alias(ClaimPartItem.paid_date),
            pl.col("tf").alias(ClaimPartItem.technical_factor),
            pl.col("material_cost_tf").alias(ClaimPartItem.part_cost_tf),
            (pl.col("material_cost_tf") * exchange_rate).alias(ClaimPartItem.part_cost_usd_tf),
            pl.col("project").alias(ClaimPartItem.project),
            pl.lit("Module").alias(ClaimPartItem.component),
        )
        .collect()
    )

    result = result.with_columns(pl.col("^.*cost.*$").round(2))
    output_dataset.write_table(result)
