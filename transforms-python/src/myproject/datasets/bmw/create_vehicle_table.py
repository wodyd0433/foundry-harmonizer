"""BMW Vehicle — unique VIN-level vehicle info from bmw_enriched.

BMW invoice fields:
  - Production_date → assembly_date
  - Registration_date → warranty_start_date
  - Series → model (vehicle model name)
  - Model_code → used for model_year lookup if needed
  - sold_date / customer_delivery_date: not available in BMW invoice → NULL
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.vehicle import Vehicle
from ...schemas.customer import Customer

# VIN 10th character (index 9) → 4-digit model year (ISO 3779 / SAE J853)
MODEL_YEAR_MAP = {
    "1": "2001",
    "2": "2002",
    "3": "2003",
    "4": "2004",
    "5": "2005",
    "6": "2006",
    "7": "2007",
    "8": "2008",
    "9": "2009",
    "A": "2010",
    "B": "2011",
    "C": "2012",
    "D": "2013",
    "E": "2014",
    "F": "2015",
    "G": "2016",
    "H": "2017",
    "J": "2018",
    "K": "2019",
    "L": "2020",
    "M": "2021",
    "N": "2022",
    "P": "2023",
    "R": "2024",
    "S": "2025",
    "T": "2026",
    "V": "2027",
    "W": "2028",
    "X": "2029",
    "Y": "2030",
}


def _build_vehicle(lazy_df: pl.LazyFrame) -> pl.DataFrame:
    """Shared transformation logic for BMW vehicle."""
    return (
        lazy_df.group_by("VIN")
        .agg(
            pl.col("Series").drop_nulls().first(),
            pl.col("Production_date").drop_nulls().first(),
            pl.col("Registration_date").drop_nulls().first(),
            pl.col("Project").drop_nulls().first(),
        )
        .with_columns(
            pl.col("VIN").str.slice(9, 1).replace(MODEL_YEAR_MAP, default=None).alias(Vehicle.model_year),
        )
        .select(
            pl.col("VIN").alias(Vehicle.vin),
            pl.col(Vehicle.model_year),
            pl.col("Series").alias(Vehicle.model),
            pl.col("Production_date").alias(Vehicle.assembly_date),
            pl.col("Registration_date").alias(Vehicle.warranty_start_date),
            pl.lit(None).cast(pl.Date).alias(Vehicle.sold_date),
            pl.lit(None).cast(pl.Date).alias(Vehicle.customer_delivery_date),
            pl.lit(Customer.BMW).alias(Vehicle.customer_id),
            pl.col("Project").alias(Vehicle.project),
        )
        .collect()
    )


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.6eec846c-588c-4a17-9c9b-05d90e0dba10",
        checks=Vehicle.checks(),
    ),
    bmw_enriched=Input("ri.foundry.main.dataset.81115616-22ad-45f5-8df9-a1ff06f8f330"),
)
def compute_1(output_dataset: LightweightOutput, bmw_enriched: LightweightInput):
    result = _build_vehicle(bmw_enriched.polars(lazy=True))
    output_dataset.write_table(result)


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.df0586d1-0561-4b8c-bef1-eafa738d7482",
        checks=Vehicle.checks(),
    ),
    bmw_enriched=Input("ri.foundry.main.dataset.6994bf0f-3d35-4ecf-9900-42c257e49a01"),
)
def compute_2(output_dataset: LightweightOutput, bmw_enriched: LightweightInput):
    result = _build_vehicle(bmw_enriched.polars(lazy=True))
    output_dataset.write_table(result)
