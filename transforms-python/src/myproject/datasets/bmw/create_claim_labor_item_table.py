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


def _build_claim_labor_item(df: pl.LazyFrame) -> pl.DataFrame:
    """Shared transformation logic for BMW claim labor item."""
    return (
        df.group_by("Claim_ID")
        .agg(
            pl.first("VIN"),
            pl.first("Labor_Cost"),
            pl.first("Credit_note_date"),
            pl.first("currency_code"),
            pl.first("technical_factor"),
            pl.first("exchange_rate_to_usd"),
            pl.first("Project"),
            pl.first("Part_basket"),
        )
        .filter(pl.col("Labor_Cost").is_not_null() & (pl.col("Labor_Cost") > 0.0))
        .with_columns(
            # BMW invoices have no labor code; use "labor" as a standard placeholder
            pl.lit("labor").alias(ClaimLaborItem.labor_code),
            pl.cum_count("Claim_ID").over("VIN", "Claim_ID").alias("_group_idx"),
        )
        .select(
            pl.concat_str(
                [
                    pl.lit(Customer.BMW),
                    pl.col("VIN"),
                    pl.col("Claim_ID"),
                    pl.col(ClaimLaborItem.labor_code),
                    pl.col("Part_basket").fill_null("unknown"),
                    pl.col("_group_idx").cast(pl.Utf8),
                ],
                separator="-",
            ).alias(ClaimLaborItem.claim_labor_item_pk),
            pl.concat_str(
                [pl.lit(Customer.BMW), pl.col("VIN"), pl.col("Claim_ID")],
                separator="-",
            ).alias(ClaimLaborItem.claim_pk),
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
            (pl.col("Labor_Cost") * pl.col("exchange_rate_to_usd") * pl.col("technical_factor")).alias(
                ClaimLaborItem.labor_cost_usd_tf
            ),
            pl.col("Project").alias(ClaimLaborItem.project),
            pl.lit("Pack").alias(ClaimLaborItem.component),
        )
        .collect()
    )


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.a92b0ac3-0a92-4d32-9762-afd32a7f4032",
        checks=ClaimLaborItem.checks(),
    ),
    bmw_enriched=Input("ri.foundry.main.dataset.81115616-22ad-45f5-8df9-a1ff06f8f330"),
)
def compute_1(output_dataset: LightweightOutput, bmw_enriched: LightweightInput):
    result = _build_claim_labor_item(bmw_enriched.polars(lazy=True))
    output_dataset.write_table(result)


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.7b563a34-167f-4f2c-a283-ec955cbd19d7",
        checks=ClaimLaborItem.checks(),
    ),
    bmw_enriched=Input("ri.foundry.main.dataset.6994bf0f-3d35-4ecf-9900-42c257e49a01"),
)
def compute_2(output_dataset: LightweightOutput, bmw_enriched: LightweightInput):
    result = _build_claim_labor_item(bmw_enriched.polars(lazy=True))
    output_dataset.write_table(result)
