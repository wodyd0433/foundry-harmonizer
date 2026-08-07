"""Volvo Vehicle — one row per unique VIN.

Derived from EV + PHEV Warranty Claim Integrated by deduplicating on VIN.
Model year is the minimum non-null upstream model year for each VIN.
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.vehicle import Vehicle
from ...schemas.customer import Customer
from ._union_ev_phev import union_ev_phev


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.d3b50947-7724-4963-b83e-c92d0abefaa1",
        checks=Vehicle.checks(),
    ),
    volvo_ev=Input("ri.foundry.main.dataset.d5b4aeb3-95c5-4e28-aa56-8e7e6aeb0c3e"),
    volvo_phev=Input("ri.foundry.main.dataset.2bd7cda5-ffc1-4e4e-8bf4-e7ea5e77a4cf"),
)
def compute(output_dataset: LightweightOutput, volvo_ev: LightweightInput, volvo_phev: LightweightInput):
    unified = union_ev_phev(volvo_ev, volvo_phev)

    result = (
        unified
        .filter(pl.col("vin").is_not_null())
        # Electrical Parts가 아닌 project를 우선 선택하도록 정렬
        .sort(pl.col("project") == "Electrical Parts")
        .group_by("vin", maintain_order=True)
        .agg(
            pl.col("model_year").drop_nulls().min().alias("model_year"),
            pl.col("model_name").drop_nulls().first(),
            pl.col("assembly_date").drop_nulls().first(),
            pl.col("delivery_date").drop_nulls().first(),
            pl.col("project").drop_nulls().first(),
        )
        .select(
            pl.col("vin").alias(Vehicle.vin),
            pl.col("model_year").cast(pl.Utf8).alias(Vehicle.model_year),
            pl.col("model_name").alias(Vehicle.model),
            pl.col("assembly_date").alias(Vehicle.assembly_date),
            pl.col("delivery_date").alias(Vehicle.warranty_start_date),
            pl.col("delivery_date").alias(Vehicle.sold_date),
            pl.col("delivery_date").alias(Vehicle.customer_delivery_date),
            pl.lit(Customer.VOLVO).alias(Vehicle.customer_id),
            pl.col("project").alias(Vehicle.project),
        )
        .collect()
    )

    output_dataset.write_table(result)
