"""BMW Claim Part Item — one row per spare-part line, including zero-cost rows.

BMW invoice: each row in enriched is already a part line item.
  - Part_Cost (Replacement_costs): the cost of the spare part for this line.
  - Spare_part_number: part number for this line.
  - technical_factor = 0.50 (stored as fraction in enriched, not percentage).

Note: All rows are included (no filter on Part_Cost > 0) to preserve stable
sequential indices across downstream pipeline stages.
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.claim_part_item import ClaimPartItem


def _build_claim_part_item(df: pl.LazyFrame) -> pl.DataFrame:
    """Shared transformation logic for BMW claim part item."""
    return (
        df.with_columns(
            pl.cum_count("Serial_part_number")
            .over("VIN", "Claim_ID", "Serial_part_number", "Part_basket")
            .alias("_group_idx"),
        )
        .select(
            pl.concat_str(
                [
                    pl.lit("BMW-"),
                    pl.col("VIN"),
                    pl.lit("-"),
                    pl.col("Claim_ID"),
                    pl.lit("-"),
                    pl.col("Serial_part_number").fill_null("unknown"),
                    pl.lit("-"),
                    pl.col("Part_basket").fill_null("unknown"),
                    pl.lit("-part"),
                    pl.lit("-"),
                    pl.col("_group_idx").cast(pl.Utf8),
                ]
            ).alias(ClaimPartItem.claim_part_item_pk),
            pl.concat_str(
                [
                    pl.lit("BMW-"),
                    pl.col("VIN"),
                    pl.lit("-"),
                    pl.col("Claim_ID"),
                ]
            ).alias(ClaimPartItem.claim_pk),
            pl.col("VIN").alias(ClaimPartItem.vin),
            pl.lit(Customer.BMW).alias(ClaimPartItem.customer_id),
            pl.col("Spare_part_number").alias(ClaimPartItem.part_number),
            pl.col("Description_of_spare_part").alias(ClaimPartItem.part_description),
            pl.lit(1).cast(pl.Int64).alias(ClaimPartItem.quantity),
            pl.col("Part_Cost").alias(ClaimPartItem.part_cost),
            pl.col("currency_code").alias(ClaimPartItem.currency_code),
            pl.col("exchange_rate_to_usd").alias(ClaimPartItem.exchange_rate_to_usd),
            (pl.col("Part_Cost") * pl.col("exchange_rate_to_usd")).alias(ClaimPartItem.part_cost_usd),
            pl.col("Credit_note_date").alias(ClaimPartItem.paid_date),
            pl.col("technical_factor").alias(ClaimPartItem.technical_factor),
            (pl.col("Part_Cost") * pl.col("technical_factor")).alias(ClaimPartItem.part_cost_tf),
            (pl.col("Part_Cost") * pl.col("exchange_rate_to_usd") * pl.col("technical_factor")).alias(
                ClaimPartItem.part_cost_usd_tf
            ),
            pl.col("Project").alias(ClaimPartItem.project),
            pl.lit("Pack").alias(ClaimPartItem.component),
        )
        .collect()
    )


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.9570d43d-31e1-4079-9917-d2f227e77811",
        checks=ClaimPartItem.checks(),
    ),
    bmw_enriched=Input("ri.foundry.main.dataset.81115616-22ad-45f5-8df9-a1ff06f8f330"),
)
def compute_1(output_dataset: LightweightOutput, bmw_enriched: LightweightInput):
    result = _build_claim_part_item(bmw_enriched.polars(lazy=True))
    output_dataset.write_table(result)


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.814fbf1f-c2ad-41c6-88e5-bd2d5bf74acb",
        checks=ClaimPartItem.checks(),
    ),
    bmw_enriched=Input("ri.foundry.main.dataset.6994bf0f-3d35-4ecf-9900-42c257e49a01"),
)
def compute_2(output_dataset: LightweightOutput, bmw_enriched: LightweightInput):
    result = _build_claim_part_item(bmw_enriched.polars(lazy=True))
    output_dataset.write_table(result)
