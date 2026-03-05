import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform


@transform.using(
    output_dataset=Output("ri.foundry.main.dataset.71a51075-82a3-45e4-a807-c29ad7fec372"),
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
            pl.col("inSrvDate").str.to_date("%m/%d/%Y", strict=False).alias("in_service_date"),
            pl.col("dealerCountry")
              .str.strip_chars()
              .replace({"USA": "UNITED STATES", "undefined": None, "": None})
              .alias("country"),
        )
        .group_by("vin")
        .agg(
            pl.col("bodyModelDesc").drop_nulls().first().alias("model"),
            pl.col("vinModelYear").drop_nulls().first().alias("model_year_vin"),
            pl.col("dealerCountry").drop_nulls().first().alias("country"),
            pl.col("in_service_date").drop_nulls().first().alias("in_service_date"),
        )
    )

    # -----------------------------------------------------------
    # 2. Deduplicate Vehicle Details → 1 row per VIN
    # -----------------------------------------------------------
    veh_deduped = (
        veh_df.with_columns(
            pl.col("warBuildDate").str.to_date("%m/%d/%Y", strict=False).alias("production_date"),
            pl.col("warrDate").str.to_date("%m/%d/%Y", strict=False).alias("warranty_start_date"),
            pl.col("soldToDate").str.to_date("%m/%d/%Y", strict=False).alias("sold_date"),
            pl.col("shipToDate").str.to_date("%m/%d/%Y", strict=False).alias("ship_date"),
        )
        .group_by("vin")
        .agg(
            pl.col("vin_model_year").drop_nulls().first().alias("model_year"),
            pl.col("bodyModel").drop_nulls().first().alias("body_model"),
            pl.col("veh_line").drop_nulls().first().alias("vehicle_line"),
            pl.col("production_date").drop_nulls().first(),
            pl.col("warranty_start_date").drop_nulls().first(),
            pl.col("sold_date").drop_nulls().first(),
            pl.col("ship_date").drop_nulls().first(),
        )
    )

    # -----------------------------------------------------------
    # 3. Join on VIN
    # -----------------------------------------------------------
    joined = veh_deduped.join(vin_deduped, on="vin", how="full", coalesce=True)

    # -----------------------------------------------------------
    # 4. Final canonical Vehicle schema
    # -----------------------------------------------------------
    result = joined.select(
        "vin",
        pl.coalesce("model_year", "model_year_vin").alias("model_year"),
        "model",
        "body_model",
        "vehicle_line",
        "production_date",
        "warranty_start_date",
        "in_service_date",
        "sold_date",
        "ship_date",
        "country",
        pl.lit("FCA").alias("customer_id"),
    )

    output_dataset.write_dataframe(result)
