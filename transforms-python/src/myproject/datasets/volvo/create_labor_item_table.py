"""Volvo Claim Labor Item — one row per claim (grouped by vin+claim_number+period).

Multiple rows per claim represent different modules; labor costs are summed.
Currency is USD → exchange_rate_to_usd = 1.0.
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.claim_labor_item import ClaimLaborItem
from ._union_ev_phev import union_ev_phev


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.91bf5954-66eb-4acf-b4fd-a1a310bb543c",
        checks=ClaimLaborItem.checks(),
    ),
    volvo_ev=Input("ri.foundry.main.dataset.d5b4aeb3-95c5-4e28-aa56-8e7e6aeb0c3e"),
    volvo_phev=Input("ri.foundry.main.dataset.2bd7cda5-ffc1-4e4e-8bf4-e7ea5e77a4cf"),
)
def compute(output_dataset: LightweightOutput, volvo_ev: LightweightInput, volvo_phev: LightweightInput):
    exchange_rate = pl.lit(1.0)

    unified = union_ev_phev(volvo_ev, volvo_phev)

    # Group by vin+claim_number+period: sum costs
    df = (
        unified
        .filter(pl.col("labor_cost").is_not_null() & (pl.col("labor_cost") > 0.0))
        .group_by("vin", "claim_number", "period")
        .agg(
            pl.first("failing_part_desc"),
            pl.col("labor_hour").cast(pl.Float64).sum().alias("labor_hours_sum"),
            pl.col("labor_cost").sum().alias("labor_cost_sum"),
            pl.first("currency"),
            pl.first("tf").fill_null(1.0).alias("technical_factor"),
            pl.first("invoiceDate"),
            pl.first("project"),
        )
    )

    result = (
        df.filter(pl.col("labor_cost_sum") > 0.0)
        .select(
            pl.concat_str([
                pl.lit(Customer.VOLVO + "-"),
                pl.col("vin"),
                pl.lit("-"),
                pl.col("claim_number"),
                pl.lit("-"),
                pl.col("period"),
                pl.lit("-labor"),
            ]).alias(ClaimLaborItem.claim_labor_item_pk),
            pl.concat_str([
                pl.lit(Customer.VOLVO + "-"),
                pl.col("vin"),
                pl.lit("-"),
                pl.col("claim_number"),
                pl.lit("-"),
                pl.col("period"),
            ]).alias(ClaimLaborItem.claim_pk),
            pl.col("vin").alias(ClaimLaborItem.vin),
            pl.lit(Customer.VOLVO).alias(ClaimLaborItem.customer_id),
            pl.lit("labor").alias(ClaimLaborItem.labor_code),
            pl.col("failing_part_desc").alias(ClaimLaborItem.labor_description),
            pl.col("labor_hours_sum").alias(ClaimLaborItem.labor_hours),
            pl.col("labor_cost_sum").alias(ClaimLaborItem.labor_cost),
            pl.when(pl.col("labor_hours_sum") > 0)
            .then(pl.col("labor_cost_sum") / pl.col("labor_hours_sum"))
            .otherwise(None)
            .cast(pl.Float64)
            .alias(ClaimLaborItem.cost_per_hour),
            pl.col("currency").alias(ClaimLaborItem.currency_code),
            exchange_rate.alias(ClaimLaborItem.exchange_rate_to_usd),
            (pl.col("labor_cost_sum") * exchange_rate).alias(ClaimLaborItem.labor_cost_usd),
            pl.col("invoiceDate").alias(ClaimLaborItem.paid_date),
            pl.col("technical_factor").alias(ClaimLaborItem.technical_factor),
            (pl.col("labor_cost_sum") * pl.col("technical_factor")).alias(ClaimLaborItem.labor_cost_tf),
            (pl.col("labor_cost_sum") * exchange_rate * pl.col("technical_factor")).alias(ClaimLaborItem.labor_cost_usd_tf),
            pl.col("project").alias(ClaimLaborItem.project),
            pl.lit("Module").alias(ClaimLaborItem.component),
        )
        .collect()
    )

    result = result.with_columns(pl.col("^.*cost.*$").round(2))
    output_dataset.write_table(result)
