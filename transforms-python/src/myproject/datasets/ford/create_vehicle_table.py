from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.vehicle import Vehicle


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.54133739-513e-4f37-9743-c532d5c79a8e",
        checks=Vehicle.checks(),
    ),
    # 48V inputs
    basic_info=Input("ri.foundry.main.dataset.eace898a-5260-481c-ba9a-4a178b0b3265"),
    claim_info_json=Input("ri.foundry.main.dataset.678b5fe5-c733-4643-ace9-302fd2e6cc22"),
    # C727 inputs
    basic_info_c727=Input("ri.foundry.main.dataset.be51093d-cbb6-4ed2-ae17-3fdc6be089c6"),
    claim_info_json_c727=Input("ri.foundry.main.dataset.26e5519e-187e-4782-a5f4-1bf80a342ff6"),
)
def compute(
    output_dataset: LightweightOutput,
    basic_info: LightweightInput,
    claim_info_json: LightweightInput,
    basic_info_c727: LightweightInput,
    claim_info_json_c727: LightweightInput,
):
    # -----------------------------------------------------------
    # 0. Concat 48V + C727 inputs
    # -----------------------------------------------------------
    basic_df = pl.concat([basic_info.polars(), basic_info_c727.polars()], how="diagonal_relaxed")
    json_df = pl.concat([claim_info_json.polars(), claim_info_json_c727.polars()], how="diagonal_relaxed")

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
