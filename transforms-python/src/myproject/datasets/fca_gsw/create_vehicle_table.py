import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.vehicle import Vehicle


@transform.using(
    output_dataset=Output("ri.foundry.main.dataset.9dafd95a-0b19-488d-870a-4759c197a3cb", checks=Vehicle.checks()),
    gsw_vehicle=Input("ri.foundry.main.dataset.6eeafd82-b800-4512-99cf-3060411274c2"),
)
def compute(
    output_dataset: LightweightOutput, gsw_vehicle: LightweightInput
) -> None:
    df = gsw_vehicle.polars()

    # -----------------------------------------------------------
    # 1. Deduplicate Vehicle Details → 1 row per VIN
    # -----------------------------------------------------------
    vehicles = (
        df.select(
            pl.col("vin"),
            pl.col("vehicle_name").alias(Vehicle.model),
            pl.col("warranty_start_date").alias(Vehicle.warranty_start_date),
            pl.col("market").alias(Vehicle.state),
        )
        .group_by("vin")
        .agg(
            pl.col(Vehicle.model).drop_nulls().first(),
            pl.col(Vehicle.warranty_start_date).drop_nulls().first(),
            pl.col(Vehicle.state).drop_nulls().first(),
        )
    )

    # -----------------------------------------------------------
    # 2. Final canonical Vehicle schema
    # -----------------------------------------------------------
    result = vehicles.select(
        pl.col("vin").alias(Vehicle.vin),
        pl.lit(None).cast(pl.Utf8).alias(Vehicle.model_year),
        pl.col(Vehicle.model),
        pl.lit(None).cast(pl.Date).alias(Vehicle.assembly_date),
        pl.col(Vehicle.warranty_start_date),
        pl.lit(None).cast(pl.Date).alias(Vehicle.sold_date),
        pl.lit(None).cast(pl.Date).alias(Vehicle.customer_delivery_date),
        pl.col(Vehicle.state),
    )

    output_dataset.write_table(result)