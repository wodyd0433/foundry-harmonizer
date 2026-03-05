import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.vehicle import Vehicle
from ...schemas.customer import Customer

COUNTRY_MAP = {"USA": "UNITED STATES", "undefined": None, "": None}


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.71a51075-82a3-45e4-a807-c29ad7fec372", checks=Vehicle.checks(Customer.FCA)
    ),
    vin_dataset=Input("ri.foundry.main.dataset.00fb46e1-4492-4e32-8845-454ac4e68712"),
    vehicle_dataset=Input("ri.foundry.main.dataset.7688d212-bda0-41a9-9cb5-0b6ca84d2091"),
)
def compute(
    output_dataset: LightweightOutput, vin_dataset: LightweightInput, vehicle_dataset: LightweightInput
) -> None:
    veh_df = vehicle_dataset.polars()
    vin_df = vin_dataset.polars()

    # -----------------------------------------------------------
    # 1. Deduplicate VIN Details → 1 row per VIN
    # -----------------------------------------------------------
    vin_deduped = (
        vin_df.with_columns(
            pl.col("inSrvDate").str.to_date("%m/%d/%Y", strict=False).alias(Vehicle.in_service_date),
            pl.col("dealerCountry").str.strip_chars().replace(COUNTRY_MAP).alias(Vehicle.country),
        )
        .group_by("vin")
        .agg(
            pl.col("bodyModelDesc").drop_nulls().first().alias(Vehicle.model),
            pl.col("vinModelYear").drop_nulls().first().alias(Vehicle.model_year),
            pl.col("dealerCountry").drop_nulls().first().alias(Vehicle.country),
            pl.col("in_service_date").drop_nulls().first().alias(Vehicle.in_service_date),
        )
    )

    # -----------------------------------------------------------
    # 2. Deduplicate Vehicle Details → 1 row per VIN
    # -----------------------------------------------------------
    veh_deduped = (
        veh_df.with_columns(
            pl.col("warBuildDate").str.to_date("%m/%d/%Y", strict=False).alias(Vehicle.production_date),
            pl.col("warrDate").str.to_date("%m/%d/%Y", strict=False).alias(Vehicle.warranty_start_date),
            pl.col("soldToDate").str.to_date("%m/%d/%Y", strict=False).alias(Vehicle.sold_date),
            pl.col("shipToDate").str.to_date("%m/%d/%Y", strict=False).alias(Vehicle.ship_date),
        )
        .group_by("vin")
        .agg(
            pl.col("vin_model_year").drop_nulls().first().alias(Vehicle.model_year),
            pl.col("bodyModel").drop_nulls().first().alias(Vehicle.body_model),
            pl.col("veh_line").drop_nulls().first().alias(Vehicle.vehicle_line),
            pl.col("production_date").drop_nulls().first(),
            pl.col("warranty_start_date").drop_nulls().first(),
            pl.col("sold_date").drop_nulls().first(),
            pl.col("ship_date").drop_nulls().first(),
        )
    )

    # -----------------------------------------------------------
    # 3. Join on VIN
    # -----------------------------------------------------------
    joined = veh_deduped.join(vin_deduped, on="vin", how="full", coalesce=True, suffix="_vin")

    # -----------------------------------------------------------
    # 4. Final canonical Vehicle schema
    # -----------------------------------------------------------
    result = joined.select(
        Vehicle.vin,
        pl.coalesce("model_year", "model_year_vin").alias(Vehicle.model_year),
        Vehicle.model,
        Vehicle.body_model,
        Vehicle.vehicle_line,
        Vehicle.production_date,
        Vehicle.warranty_start_date,
        Vehicle.in_service_date,
        Vehicle.sold_date,
        Vehicle.ship_date,
        Vehicle.country,
        pl.lit(Customer.FCA).alias(Customer.customer_id),
    )

    output_dataset.write_dataframe(result)
