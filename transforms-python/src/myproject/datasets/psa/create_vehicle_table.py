"""PSA Vehicle — Unified vehicle table from psa_expenses_unified.

Deduplicates by VIN (PK) and maps to the canonical Vehicle schema.
Sources:
  - vehicle → model (e.g., "3008 (P84E)")
  - production_date → assembly_date
  - warranty_start_date → warranty_start_date
  - model_year extracted from production_date year
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.vehicle import Vehicle
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/PSA/Harmonized/PSA Vehicle",
        checks=Vehicle.checks(),
    ),
    psa_unified=Input("ri.foundry.main.dataset.c067f526-567a-4ef9-b8fd-b7cc9197213f"),
)
def compute(output_dataset: LightweightOutput, psa_unified: LightweightInput) -> None:
    df = psa_unified.polars()

    # -----------------------------------------------------------
    # 1. Select vehicle-relevant columns + type conversion
    # -----------------------------------------------------------
    df = df.select(
        "vin",
        pl.col("vehicle").alias("_model"),
        pl.col("production_date").str.to_date("%Y-%m-%d", strict=False).alias("_assembly_date"),
        pl.col("warranty_start_date").str.to_date("%Y-%m-%d", strict=False).alias("_warranty_start_date"),
        pl.col("project").alias("_project"),
    ).filter(pl.col("vin").is_not_null())

    # -----------------------------------------------------------
    # 2. Deduplicate by VIN → 1 row per VIN
    #    Take first non-null value for each field
    # -----------------------------------------------------------
    agg = df.group_by("vin").agg(
        pl.col("_model").drop_nulls().first(),
        pl.col("_assembly_date").drop_nulls().first(),
        pl.col("_warranty_start_date").drop_nulls().first(),
        pl.col("_project").drop_nulls().first(),
    )

    # -----------------------------------------------------------
    # 3. Derive model_year from production_date year
    # -----------------------------------------------------------
    agg = agg.with_columns(
        pl.col("_assembly_date").dt.year().cast(pl.Utf8).alias("_model_year"),
    )

    # -----------------------------------------------------------
    # 4. Final canonical Vehicle schema
    # -----------------------------------------------------------
    result = agg.select(
        pl.col("vin").alias(Vehicle.vin),
        pl.col("_model_year").alias(Vehicle.model_year),
        pl.col("_model").alias(Vehicle.model),
        pl.col("_assembly_date").alias(Vehicle.assembly_date),
        pl.col("_warranty_start_date").alias(Vehicle.warranty_start_date),
        pl.lit(None).cast(pl.Date).alias(Vehicle.sold_date),
        pl.lit(None).cast(pl.Date).alias(Vehicle.customer_delivery_date),
        pl.lit(Customer.PSA).alias(Vehicle.customer_id),
        pl.col("_project").alias(Vehicle.project),
    )

    output_dataset.write_table(result)
