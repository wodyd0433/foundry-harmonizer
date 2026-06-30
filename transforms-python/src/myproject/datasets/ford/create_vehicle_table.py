from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.vehicle import Vehicle
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.54133739-513e-4f37-9743-c532d5c79a8e",
        checks=Vehicle.checks(),
    ),
    # Unified inputs (48V + C727 already merged)
    basic_info=Input(
        "ri.foundry.main.dataset.2490a8ef-24df-41b7-b61e-15a370c0379a",
    ),
    claim_info_json=Input(
        "ri.foundry.main.dataset.670a642f-a61c-47f9-ae02-40521227fb23",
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
        .group_by("VIN")
        .agg(
            pl.col("Vehicle_Name").drop_nulls().first(),
            pl.col("Vehicle_Assembly_Date").drop_nulls().first(),
            pl.col("Warranty_Start_Date").drop_nulls().first(),
            pl.col("Vehicle_Sold_Date").drop_nulls().first(),
            pl.col("Vechicle_Received_Date").drop_nulls().first(),
            pl.col("Project_Name").drop_nulls().first(),
        )
        .select(
            pl.col("VIN").alias("vin"),
            pl.col("Vehicle_Name").alias(Vehicle.model),
            pl.col("Vehicle_Assembly_Date").str.to_date("%Y-%m-%d", strict=False).alias(Vehicle.assembly_date),
            pl.col("Warranty_Start_Date").str.to_date("%Y-%m-%d", strict=False).alias(Vehicle.warranty_start_date),
            pl.col("Vehicle_Sold_Date").str.to_date("%Y-%m-%d", strict=False).alias(Vehicle.sold_date),
            pl.col("Vechicle_Received_Date").str.to_date("%Y-%m-%d", strict=False).alias(Vehicle.customer_delivery_date),
            pl.col("Project_Name").alias(Vehicle.project),
        )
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
            pl.lit(Customer.FORD).alias(Vehicle.customer_id),
            pl.col(Vehicle.project),
        )
    )

    output_dataset.write_table(result)
