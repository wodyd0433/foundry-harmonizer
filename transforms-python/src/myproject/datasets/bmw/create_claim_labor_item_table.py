"""BMW Claim Labor Item — one row per Claim_ID for labor (Remuneration) cost.

BMW invoice: Labor_Cost (Remuneration_cost) is a claim-level value repeated on
every part line. We group by Claim_ID and take first() to get one labor item
per claim, filtering out claims with zero or null labor cost.

Notes:
  - labor_hours: not available in BMW invoice → NULL
  - cost_per_hour: not computable → NULL
  - labor_code: not available in BMW invoice; defaulted to "labor"
  - labor_description: not available → NULL
  - technical_factor = 0.50 (stored as fraction in enriched, not percentage).
"""
import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.claim_labor_item import ClaimLaborItem


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.ed3c1303-7a88-452b-b1fe-d8ec35696285",
        checks=ClaimLaborItem.checks(),
    ),
    bmw_enriched=Input("ri.foundry.main.dataset.7a077fd4-08bb-47ac-8924-b0ee16085ea6"),
)
def compute(output_dataset: LightweightOutput, bmw_enriched: LightweightInput):
    # -----------------------------------------------------------
    # Group by Claim_ID: one labor item per claim
    # Filter claims with non-null, positive Labor_Cost
    # -----------------------------------------------------------
    result = (
        bmw_enriched.polars(lazy=True)
        .group_by("Claim_ID")
        .agg(
            pl.first("VIN"),
            pl.first("Labor_Cost"),
            pl.first("Credit_note_date"),
            pl.first("currency_code"),
            pl.first("technical_factor"),
            pl.first("exchange_rate_to_usd"),
            pl.first("Model_code"),
        )
        .filter(
            pl.col("Labor_Cost").is_not_null() & (pl.col("Labor_Cost") > 0.0)
        )
        .with_columns(
            # BMW invoices have no labor code; use "labor" as a standard placeholder
            pl.lit("labor").alias(ClaimLaborItem.labor_code),
        )
        .select(
            pl.concat_str([
                pl.lit("BMW-"),
                pl.col("VIN"),
                pl.lit("-"),
                pl.col("Claim_ID"),
                pl.lit("-"),
                pl.col(ClaimLaborItem.labor_code),
            ]).alias(ClaimLaborItem.claim_labor_item_pk),
            pl.concat_str([
                pl.lit("BMW-"),
                pl.col("VIN"),
                pl.lit("-"),
                pl.col("Claim_ID"),
            ]).alias(ClaimLaborItem.claim_pk),
            pl.col("VIN").alias(ClaimLaborItem.vin),
            pl.lit(Customer.BMW).alias(ClaimLaborItem.customer_id),
            pl.col(ClaimLaborItem.labor_code),
            pl.lit(None).cast(pl.Utf8).alias(ClaimLaborItem.labor_description),
            pl.lit(None).cast(pl.Float64).alias(ClaimLaborItem.labor_hours),
            pl.col("Labor_Cost").alias(ClaimLaborItem.labor_cost),
            pl.lit(None).cast(pl.Float64).alias(ClaimLaborItem.cost_per_hour),
            pl.col("currency_code").alias(ClaimLaborItem.currency_code),
            pl.col("exchange_rate_to_usd").alias(ClaimLaborItem.exchange_rate_to_usd),
            (pl.col("Labor_Cost") * pl.col("exchange_rate_to_usd")).alias(ClaimLaborItem.labor_cost_usd),
            pl.col("Credit_note_date").alias(ClaimLaborItem.paid_date),
            pl.col("technical_factor").alias(ClaimLaborItem.technical_factor),
            (pl.col("Labor_Cost") * pl.col("technical_factor")).alias(ClaimLaborItem.labor_cost_tf),
            (pl.col("Labor_Cost") * pl.col("exchange_rate_to_usd") * pl.col("technical_factor")).alias(ClaimLaborItem.labor_cost_usd_tf),
            pl.col("Model_code").alias(ClaimLaborItem.project),
        )
        .collect()
    )

    output_dataset.write_table(result)
