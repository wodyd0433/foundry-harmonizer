"""Volvo Vehicle — one row per unique VIN.

Derived from EV + PHEV Warranty Claim Integrated by deduplicating on VIN.
Model year is derived from VIN 10th character encoding.
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.vehicle import Vehicle
from ...schemas.customer import Customer
from ._union_ev_phev import union_ev_phev


# VIN 10th character → Model Year mapping
VIN_YEAR_MAP = {
    "A": 2010, "B": 2011, "C": 2012, "D": 2013, "E": 2014,
    "F": 2015, "G": 2016, "H": 2017, "J": 2018, "K": 2019,
    "L": 2020, "M": 2021, "N": 2022, "P": 2023, "R": 2024,
    "S": 2025, "T": 2026, "V": 2027, "W": 2028, "X": 2029,
    "Y": 2030, "1": 2031, "2": 2032, "3": 2033, "4": 2034,
    "5": 2035, "6": 2036, "7": 2037, "8": 2038, "9": 2039,
}


def vin_to_model_year(vin: str) -> str:
    """Extract model year from VIN 10th character, return as string."""
    if vin is None or len(vin) < 10:
        return None
    year = VIN_YEAR_MAP.get(vin[9].upper(), None)
    return str(year) if year else None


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
            pl.col("model_name").drop_nulls().first(),
            pl.col("assembly_date").drop_nulls().first(),
            pl.col("delivery_date").drop_nulls().first(),
            pl.col("project").drop_nulls().first(),
        )
        .with_columns(
            pl.col("vin").map_elements(vin_to_model_year, return_dtype=pl.Utf8).alias("model_year"),
        )
        .select(
            pl.col("vin").alias(Vehicle.vin),
            pl.col("model_year").alias(Vehicle.model_year),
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
