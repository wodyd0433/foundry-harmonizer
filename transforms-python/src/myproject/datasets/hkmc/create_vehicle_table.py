"""HKMC Vehicle harmonization.

Extracts unique vehicles (by VIN) from the HKMC intermediate dataset
to produce the common Vehicle schema.
"""
from transforms.api import transform, Input, Output, LightweightInput, LightweightOutput
import polars as pl

from ...schemas.vehicle import Vehicle
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.caa36dcb-5905-4cfd-90a8-12d73c92ad3c",
        checks=Vehicle.checks(),
    ),
    hkmc_intermediate=Input("ri.foundry.main.dataset.6ff0db87-4e20-445c-86f8-0673c5e9e04a"),
)
def compute(
    output_dataset: LightweightOutput,
    hkmc_intermediate: LightweightInput,
):
    df = hkmc_intermediate.polars()

    # Replace null/empty VIN with "Null" string (VIN is the PK — must be non-null)
    df = df.with_columns(
        pl.col("vin").fill_null("Null").replace("", "Null"),
    )

    # Deduplicate by VIN, keeping the first non-null values
    vehicles = (
        df.sort("repair_date", descending=True)
        .group_by("vin")
        .agg(
            pl.col("vehicle_model").drop_nulls().first().alias("model"),
            pl.col("assembly_date").drop_nulls().first().alias("assembly_date"),
            pl.col("sold_date").drop_nulls().first().alias("sold_date"),
            pl.col("project").drop_nulls().first().alias("project"),
        )
    )

    result = vehicles.select(
        pl.col("vin").alias(Vehicle.vin),
        pl.lit(None).cast(pl.Utf8).alias(Vehicle.model_year),
        pl.col("model").alias(Vehicle.model),
        pl.col("assembly_date").alias(Vehicle.assembly_date),
        pl.col("sold_date").alias(Vehicle.warranty_start_date),
        pl.col("sold_date").alias(Vehicle.sold_date),
        pl.lit(None).cast(pl.Date).alias(Vehicle.customer_delivery_date),
        pl.lit(Customer.HKMC).alias(Vehicle.customer_id),
        pl.col("project").alias(Vehicle.project),
    )

    output_dataset.write_table(result)
