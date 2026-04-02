"""JLR Vehicle — Merge Quarterly + Sample Market, DISTINCT VIN vehicle info."""
import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.vehicle import Vehicle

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
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/JLR/Harmonized/JLR Vehicle",
        checks=Vehicle.checks(),
    ),
    qtr_enriched=Input("ri.foundry.main.dataset.c0a124bf-12f2-4694-99e8-05cb2bcc68dd"),
    qtr_quarterly=Input("ri.foundry.main.dataset.65f00a5c-d4e5-4146-aeee-520aed82daa1"),
    sm_enriched=Input("ri.foundry.main.dataset.af7ae0e0-6642-49a7-8388-6736adedb60a"),
    sm_samplemarket=Input("ri.foundry.main.dataset.929645a0-be26-4532-aa34-f32f146d9f1d"),
)
def compute(
    output_dataset: LightweightOutput,
    qtr_enriched: LightweightInput,
    qtr_quarterly: LightweightInput,
    sm_enriched: LightweightInput,
    sm_samplemarket: LightweightInput,
):
    # -----------------------------------------------------------
    # 1. Quarterly: extract vehicle info
    # -----------------------------------------------------------
    qtr_cdd = (
        qtr_quarterly.polars(lazy=True)
        .select(
            pl.col("VIN"),
            pl.col("Customer_Delivery_Date").str.to_date("%Y-%m-%d", strict=False).alias("customer_delivery_date"),
        )
        .unique(subset=["VIN"])
    )

    qtr_vehicles = (
        qtr_enriched.polars(lazy=True)
        .select("VIN", "vehicle_name", "vehicle_assembly_date", "warranty_start_date", "vehicle_sold_date")
        .unique(subset=["VIN"])
        .with_columns(
            pl.col("VIN").str.slice(9, 1).replace(MODEL_YEAR_MAP, default=None).alias(Vehicle.model_year),
            pl.col("vehicle_assembly_date").str.to_date("%Y-%m-%d", strict=False).alias(Vehicle.assembly_date),
            pl.col("warranty_start_date").str.to_date("%Y-%m-%d", strict=False).alias(Vehicle.warranty_start_date),
            pl.col("vehicle_sold_date").str.to_date("%Y-%m-%d", strict=False).alias(Vehicle.sold_date),
        )
        .join(qtr_cdd, on="VIN", how="left")
        .select(
            pl.col("VIN").alias(Vehicle.vin),
            pl.col(Vehicle.model_year),
            pl.col("vehicle_name").alias(Vehicle.model),
            pl.col(Vehicle.assembly_date),
            pl.col(Vehicle.warranty_start_date),
            pl.col(Vehicle.sold_date),
            pl.col("customer_delivery_date").alias(Vehicle.customer_delivery_date),
            pl.lit(None).cast(pl.Utf8).alias(Vehicle.state),
        )
    )

    # -----------------------------------------------------------
    # 2. Sample Market: extract vehicle info
    # -----------------------------------------------------------
    sm_cdd = (
        sm_samplemarket.polars(lazy=True)
        .select(
            pl.col("VIN"),
            pl.col("Customer_Delivery_Date").str.to_date("%Y-%m-%d", strict=False).alias("customer_delivery_date"),
        )
        .unique(subset=["VIN"])
    )

    sm_vehicles = (
        sm_enriched.polars(lazy=True)
        .select("VIN", "issue_vehicle_name", "issue_vehicle_assembly_date", "issue_warranty_start_date", "issue_vehicle_sold_date")
        .unique(subset=["VIN"])
        .with_columns(
            pl.col("VIN").str.slice(9, 1).replace(MODEL_YEAR_MAP, default=None).alias(Vehicle.model_year),
            pl.col("issue_vehicle_assembly_date").str.to_date("%Y-%m-%d", strict=False).alias(Vehicle.assembly_date),
            pl.col("issue_warranty_start_date").str.to_date("%Y-%m-%d", strict=False).alias(Vehicle.warranty_start_date),
            pl.col("issue_vehicle_sold_date").str.to_date("%Y-%m-%d", strict=False).alias(Vehicle.sold_date),
        )
        .join(sm_cdd, on="VIN", how="left")
        .select(
            pl.col("VIN").alias(Vehicle.vin),
            pl.col(Vehicle.model_year),
            pl.col("issue_vehicle_name").alias(Vehicle.model),
            pl.col(Vehicle.assembly_date),
            pl.col(Vehicle.warranty_start_date),
            pl.col(Vehicle.sold_date),
            pl.col("customer_delivery_date").alias(Vehicle.customer_delivery_date),
            pl.lit(None).cast(pl.Utf8).alias(Vehicle.state),
        )
    )

    # -----------------------------------------------------------
    # 3. Merge QTR + SM and deduplicate by VIN
    # -----------------------------------------------------------
    result = pl.concat([qtr_vehicles.collect(), sm_vehicles.collect()]).unique(subset=[Vehicle.vin], keep="first")

    output_dataset.write_table(result)
