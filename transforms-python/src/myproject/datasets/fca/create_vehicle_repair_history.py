import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.vehicle_repair_history import VehicleRepairHistory


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.1a651ce8-a424-4b3d-baf6-8c6ef6ce75c2", checks=VehicleRepairHistory.checks()
    ),
    input_dataset=Input("ri.foundry.main.dataset.8a6daeeb-d620-4d3b-91d3-c7a5d3255c49"),
)
def compute(output_dataset: LightweightOutput, input_dataset: LightweightInput) -> None:
    df = input_dataset.polars()

    df = df.with_columns(
        pl.col("narrative_date").str.to_date("%m/%d/%Y", strict=False).alias(VehicleRepairHistory.date),
    )

    # Generate PK as {vin}-{n} where n is a row number increasing with date within each VIN
    df = df.sort("vin", VehicleRepairHistory.date).with_columns(
        (pl.col("vin") + pl.lit("-") + pl.cum_count("vin").over("vin").cast(pl.Utf8)).alias(
            VehicleRepairHistory.vehicle_repair_history_pk
        ),
    )

    df = df.select(
        pl.col(VehicleRepairHistory.vehicle_repair_history_pk),
        pl.col("vin").alias(VehicleRepairHistory.vin),
        pl.col("mileage").cast(pl.Int64).alias(VehicleRepairHistory.mileage),
        pl.col("narrative").alias(VehicleRepairHistory.comment),
        pl.col("report_number").alias(VehicleRepairHistory.report_id),
        pl.col(VehicleRepairHistory.date),
    )

    output_dataset.write_table(df)
