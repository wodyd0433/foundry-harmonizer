"""JLR Vehicle — Merge Quarterly + Sample Market, DISTINCT VIN vehicle info."""
import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.vehicle import Vehicle
from ...schemas.customer import Customer

# VIN 10th character (index 9) → 4-digit year (ISO 3779 / SAE J853)
MODEL_YEAR_MAP = {
    "1": "2001", "2": "2002", "3": "2003", "4": "2004", "5": "2005",
    "6": "2006", "7": "2007", "8": "2008", "9": "2009",
    "A": "2010", "B": "2011", "C": "2012", "D": "2013", "E": "2014",
    "F": "2015", "G": "2016", "H": "2017", "J": "2018", "K": "2019",
    "L": "2020", "M": "2021", "N": "2022", "P": "2023", "R": "2024",
    "S": "2025", "T": "2026", "V": "2027", "W": "2028", "X": "2029",
    "Y": "2030",
}


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.40d15429-5985-4fe4-8c56-37b3825b8bb6",
        checks=Vehicle.checks(),
    ),
    qtr_enriched=Input("ri.foundry.main.dataset.01a8ad36-b5e5-4722-a80e-79f5757efd96"),  # quarterly_enriched,
    sm_enriched=Input("ri.foundry.main.dataset.d9721cdb-6a31-424b-9eb7-f691f7b5464c"),  # samplemarket_enriched,
)
def compute(
    output_dataset: LightweightOutput,
    qtr_enriched: LightweightInput,
    sm_enriched: LightweightInput,
):
    # -----------------------------------------------------------
    # 1. Quarterly: extract vehicle info
    # Customer_Delivery_Date is not available in the JLR invoice (always NULL)
    # -----------------------------------------------------------
    qtr_vehicles = (
        qtr_enriched.polars(lazy=True)
        .select("VIN", "vehicle_name", "vehicle_assembly_date", "warranty_start_date", "vehicle_sold_date", "project")
        .group_by("VIN")
        .agg(
            pl.col("vehicle_name").drop_nulls().first(),
            pl.col("vehicle_assembly_date").drop_nulls().first(),
            pl.col("warranty_start_date").drop_nulls().first(),
            pl.col("vehicle_sold_date").drop_nulls().first(),
            pl.col("project").drop_nulls().first(),
        )
        .with_columns(
            pl.col("VIN").str.slice(9, 1).replace(MODEL_YEAR_MAP, default=None).alias(Vehicle.model_year),
            pl.col("vehicle_assembly_date").str.to_date("%Y-%m-%d", strict=False).alias(Vehicle.assembly_date),
            pl.col("warranty_start_date").str.to_date("%Y-%m-%d", strict=False).alias(Vehicle.warranty_start_date),
            pl.col("vehicle_sold_date").str.to_date("%Y-%m-%d", strict=False).alias(Vehicle.sold_date),
        )
        .select(
            pl.col("VIN").alias(Vehicle.vin),
            pl.col(Vehicle.model_year),
            pl.col("vehicle_name").alias(Vehicle.model),
            pl.col(Vehicle.assembly_date),
            pl.col(Vehicle.warranty_start_date),
            pl.col(Vehicle.sold_date),
            pl.lit(None).cast(pl.Date).alias(Vehicle.customer_delivery_date),
            pl.lit(Customer.JLR).alias(Vehicle.customer_id),
            pl.col("project").alias(Vehicle.project),
        )
    )

    # -----------------------------------------------------------
    # 2. Sample Market: extract vehicle info
    # -----------------------------------------------------------
    sm_vehicles = (
        sm_enriched.polars(lazy=True)
        .select("VIN", "vehicle_name", "vehicle_assembly_date", "warranty_start_date", "vehicle_sold_date", "project")
        .group_by("VIN")
        .agg(
            pl.col("vehicle_name").drop_nulls().first(),
            pl.col("vehicle_assembly_date").drop_nulls().first(),
            pl.col("warranty_start_date").drop_nulls().first(),
            pl.col("vehicle_sold_date").drop_nulls().first(),
            pl.col("project").drop_nulls().first(),
        )
        .with_columns(
            pl.col("VIN").str.slice(9, 1).replace(MODEL_YEAR_MAP, default=None).alias(Vehicle.model_year),
            pl.col("vehicle_assembly_date").str.to_date("%Y-%m-%d", strict=False).alias(Vehicle.assembly_date),
            pl.col("warranty_start_date").str.to_date("%Y-%m-%d", strict=False).alias(Vehicle.warranty_start_date),
            pl.col("vehicle_sold_date").str.to_date("%Y-%m-%d", strict=False).alias(Vehicle.sold_date),
        )
        .select(
            pl.col("VIN").alias(Vehicle.vin),
            pl.col(Vehicle.model_year),
            pl.col("vehicle_name").alias(Vehicle.model),
            pl.col(Vehicle.assembly_date),
            pl.col(Vehicle.warranty_start_date),
            pl.col(Vehicle.sold_date),
            pl.lit(None).cast(pl.Date).alias(Vehicle.customer_delivery_date),
            pl.lit(Customer.JLR).alias(Vehicle.customer_id),
            pl.col("project").alias(Vehicle.project),
        )
    )

    # -----------------------------------------------------------
    # 3. Merge QTR + SM and deduplicate by VIN
    # -----------------------------------------------------------
    sm_collected = sm_enriched.polars()
    result = (pl.concat([qtr_vehicles.collect(), sm_vehicles.collect()]) if not sm_collected.is_empty() else qtr_vehicles.collect()).unique(subset=[Vehicle.vin], keep="first")

    output_dataset.write_table(result)
