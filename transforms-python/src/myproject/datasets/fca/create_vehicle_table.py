import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.vehicle import Vehicle
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output("ri.foundry.main.dataset.71a51075-82a3-45e4-a807-c29ad7fec372", checks=Vehicle.checks()),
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
    #    Sources: bodyModelDesc (model), vinModelYear (model_year),
    #    inSrvDate (in-service date = warranty start date)
    #
    #    inSrvDate from VIN Details is used as the primary source for
    #    warranty_start_date because it has 99.6% coverage vs only ~34%
    #    for warrDate from Vehicle HTML (vehicleExecute). The GCS Vehicle
    #    tab often returns empty date fields due to session/context issues.
    # -----------------------------------------------------------
    vin_deduped = (
        vin_df.with_columns(
            pl.col("inSrvDate").str.to_date("%m/%d/%Y", strict=False).alias("vin_warranty_start_date"),
        )
        .group_by("vin")
        .agg(
            pl.col("bodyModelDesc").drop_nulls().first().alias(Vehicle.model),
            pl.col("vinModelYear").drop_nulls().first().alias(Vehicle.model_year),
            pl.col("vin_warranty_start_date").drop_nulls().first(),
        )
    )

    # -----------------------------------------------------------
    # 2. Deduplicate Vehicle Details → 1 row per VIN
    #    Sources: warBuildDate, warrDate, soldToDate, shipToDate
    #    warrDate is kept as a fallback for warranty_start_date
    # -----------------------------------------------------------
    veh_deduped = (
        veh_df.with_columns(
            pl.col("warBuildDate").str.to_date("%m/%d/%Y", strict=False).alias(Vehicle.assembly_date),
            pl.col("warrDate").str.to_date("%m/%d/%Y", strict=False).alias("veh_warranty_start_date"),
            pl.col("soldToDate").str.to_date("%m/%d/%Y", strict=False).alias(Vehicle.sold_date),
            pl.lit(None).cast(pl.Date).alias(Vehicle.customer_delivery_date),
        )
        .group_by("vin")
        .agg(
            pl.col("assembly_date").drop_nulls().first(),
            pl.col("veh_warranty_start_date").drop_nulls().first(),
            pl.col("sold_date").drop_nulls().first(),
            pl.col("customer_delivery_date").drop_nulls().first(),
        )
    )

    # -----------------------------------------------------------
    # 3. Join on VIN
    # -----------------------------------------------------------
    joined = veh_deduped.join(vin_deduped, on="vin", how="full", coalesce=True)

    # -----------------------------------------------------------
    # 4. Final canonical Vehicle schema
    #    warranty_start_date: prefer inSrvDate from VIN Details (99.6% coverage),
    #    fall back to warrDate from Vehicle HTML if inSrvDate is missing.
    # -----------------------------------------------------------
    result = joined.select(
        Vehicle.vin,
        Vehicle.model_year,
        Vehicle.model,
        Vehicle.assembly_date,
        pl.coalesce("vin_warranty_start_date", "veh_warranty_start_date").alias(Vehicle.warranty_start_date),
        Vehicle.sold_date,
        Vehicle.customer_delivery_date,
        pl.lit(Customer.FCA).alias(Vehicle.customer_id),
        pl.lit(None).cast(pl.Utf8).alias(Vehicle.project),
    )

    output_dataset.write_table(result)
