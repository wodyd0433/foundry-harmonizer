"""BMW Claim Part Item — one row per spare-part line (Line_No) with non-zero Part_Cost.

BMW invoice: each row in enriched is already a part line item.
  - Part_Cost (Replacement_costs): the cost of the spare part for this line.
  - Spare_part_number: part number for this line.
  - Line_No: line identifier within the claim.
  - technical_factor = 0.50 (stored as fraction in enriched, not percentage).
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.claim_part_item import ClaimPartItem


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.682eee75-e3c7-4c7c-92e4-c7d15b2f237c",
        checks=ClaimPartItem.checks(),
    ),
    bmw_enriched=Input("ri.foundry.main.dataset.7a077fd4-08bb-47ac-8924-b0ee16085ea6"),
)
def compute(output_dataset: LightweightOutput, bmw_enriched: LightweightInput):
    # -----------------------------------------------------------
    # Each enriched row is a spare-part line: select directly,
    # filter to rows with a valid Part_Cost.
    # -----------------------------------------------------------
    result = (
        bmw_enriched.polars(lazy=True)
        .filter(pl.col("Part_Cost").is_not_null() & (pl.col("Part_Cost") > 0.0))
        .select(
            pl.concat_str(
                [
                    pl.lit("BMW-"),
                    pl.col("VIN"),
                    pl.lit("-"),
                    pl.col("Claim_ID"),
                    pl.lit("-"),
                    pl.col("Line_No").fill_null("0"),
                    pl.lit("-"),
                    pl.col("Spare_part_number").fill_null("unknown"),
                    pl.lit("-part"),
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

    output_dataset.write_table(result)
