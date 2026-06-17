"""BMW Seongeun Claim Labor Item — one row per Claim_ID for labor (Remuneration) cost.

This version reads directly from the raw "Warranty claims" datasets in the
Without Capping Invoices folder (ri.compass.main.folder.e9a0491f-…),
concatenates them into a single dataset, and then derives the labor-item table.

Because the raw invoices do not contain enriched columns (currency_code,
technical_factor, exchange_rate_to_usd), those columns are defaulted:
  - currency_code: "EUR" (BMW invoices are denominated in EUR)
  - exchange_rate_to_usd: NULL (not available in raw data)
  - technical_factor: 0.50 (stored as fraction, not percentage)

Column mapping from raw → enriched naming:
  Chassis-Number  → VIN
  Remuneration_cost → Labor_Cost
  Credit_note_date  → Credit_note_date (same)
  Project           → not available in raw; defaulted to NULL
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.claim_labor_item import ClaimLaborItem


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Logic/Pipelines/Common/datasets/bmw_seongeun/claim_labor_item_table",
        checks=ClaimLaborItem.checks(),
    ),
    warranty_claims_2025=Input("ri.foundry.main.dataset.b956783f-b7a3-4fe6-a311-f227eece2d50"),
    warranty_claims_2024=Input("ri.foundry.main.dataset.482945a7-d004-4d36-89f3-d3ecaa8b1651"),
    warranty_claims_2023=Input("ri.foundry.main.dataset.b1a0c9e3-772c-4992-913a-b4f1d96024fa"),
)
def compute(
    output_dataset: LightweightOutput,
    warranty_claims_2025: LightweightInput,
    warranty_claims_2024: LightweightInput,
    warranty_claims_2023: LightweightInput,
):
    # ------------------------------------------------------------------
    # 1. Read each Warranty claims dataset and select relevant columns
    #    with unified types (cast to handle minor type differences)
    # ------------------------------------------------------------------
    common_cols = ["Claim_ID", "Chassis-Number", "Remuneration_cost", "Credit_note_date"]

    def read_and_normalise(inp: LightweightInput) -> pl.LazyFrame:
        return (
            inp.polars(lazy=True)
            .select(
                pl.col("Claim_ID").cast(pl.Utf8),
                pl.col("Chassis-Number").alias("VIN"),
                pl.col("Remuneration_cost").cast(pl.Float64).alias("Labor_Cost"),
                pl.col("Credit_note_date"),
            )
        )

    df_2025 = read_and_normalise(warranty_claims_2025)
    df_2024 = read_and_normalise(warranty_claims_2024)
    df_2023 = read_and_normalise(warranty_claims_2023)

    combined = pl.concat([df_2025, df_2024, df_2023], how="vertical_relaxed")

    # ------------------------------------------------------------------
    # 2. Group by Claim_ID: one labor item per claim
    #    Filter claims with non-null, positive Labor_Cost
    # ------------------------------------------------------------------
    TECHNICAL_FACTOR = 0.50

    result = (
        combined
        .group_by("Claim_ID")
        .agg(
            pl.first("VIN"),
            pl.first("Labor_Cost"),
            pl.first("Credit_note_date"),
        )
        .filter(pl.col("Labor_Cost").is_not_null() & (pl.col("Labor_Cost") > 0.0))
        .with_columns(
            pl.lit("labor").alias(ClaimLaborItem.labor_code),
            pl.lit("EUR").alias("currency_code"),
            pl.lit(None).cast(pl.Float64).alias("exchange_rate_to_usd"),
            pl.lit(TECHNICAL_FACTOR).alias("technical_factor"),
            pl.lit(None).cast(pl.Utf8).alias("Project"),
        )
        .select(
            pl.concat_str(
                [pl.lit(Customer.BMW), pl.col("VIN"), pl.col("Claim_ID"), pl.col(ClaimLaborItem.labor_code)],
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

    output_dataset.write_table(result)
