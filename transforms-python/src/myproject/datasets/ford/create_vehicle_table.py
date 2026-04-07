from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.vehicle import Vehicle


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.54133739-513e-4f37-9743-c532d5c79a8e",
        checks=Vehicle.checks(),
    ),
    # Unified inputs (48V + C727 already merged)
    basic_info=Input(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing"
        "/Datasets/Customers/Ford/Unified/TFT_1/TFT_1 Ford Basic Info",
    ),
    claim_info_json=Input(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing"
        "/Datasets/Customers/Ford/Unified/GSAR/GSAR Claim Info JSON",
    ),
)
def compute(
    output_dataset: LightweightOutput,
    basic_info: LightweightInput,
    claim_info_json: LightweightInput,
):
    basic_df = basic_info.polars()
    json_df = claim_info_json.polars()

    # -----------------------------------------------------------
    # 1. Extract model_year from GSAR Claim Info JSON
    #    - model_yr column already parsed, deduplicate by VIN
    # -----------------------------------------------------------
    model_year_df = (
        json_df
        .filter(pl.col("model_yr").is_not_null())
        .select(
            pl.col("vin"),
            pl.col("model_yr").alias(Vehicle.model_year),
        )
        .unique(subset=["vin"], keep="first")
    )

    # -----------------------------------------------------------
    # 2. Extract vehicle info from Basic Info (one row per VIN)
    # -----------------------------------------------------------
    vehicles = (
        basic_df
        .select(
            pl.col("VIN").alias("vin"),
            pl.col("Vehicle_Name").alias(Vehicle.model),
            pl.col("Vehicle_Assembly_Date").str.to_date("%Y-%m-%d", strict=False).alias(Vehicle.assembly_date),
            pl.col("Warranty_Start_Date").str.to_date("%Y-%m-%d", strict=False).alias(Vehicle.warranty_start_date),
            pl.col("Vehicle_Sold_Date").str.to_date("%Y-%m-%d", strict=False).alias(Vehicle.sold_date),
            pl.col("Vechicle_Received_Date").str.to_date("%Y-%m-%d", strict=False).alias(Vehicle.customer_delivery_date),
            pl.col("City").alias(Vehicle.state),
        )
        .unique(subset=["vin"], keep="first")
    )

    # -----------------------------------------------------------
    # 3. Join with model_year and produce final output
    # -----------------------------------------------------------
    result = (
        vehicles
        .join(model_year_df, on="vin", how="left")
        .select(
            pl.col("vin").alias(Vehicle.vin),
            pl.col(Vehicle.model_year),
            pl.col(Vehicle.model),
            pl.col(Vehicle.assembly_date),
            pl.col(Vehicle.warranty_start_date),
            pl.col(Vehicle.sold_date),
            pl.col(Vehicle.customer_delivery_date),
            pl.col(Vehicle.state),
        )
    )

    output_dataset.write_table(result)
