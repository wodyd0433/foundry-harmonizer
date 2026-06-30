import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.vehicle import Vehicle
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.aa9d34d4-a1e7-4ea1-939c-f72caf69921f",
        checks=Vehicle.checks(),
    ),
    input_dataset=Input("ri.foundry.main.dataset.625a3e0e-f74b-4d35-b5c8-e6c969db0695"),
)
def compute(
    output_dataset: LightweightOutput,
    input_dataset: LightweightInput,
) -> None:
    input_df = input_dataset.polars()

    # -----------------------------------------------------------
    # 1. Parse date columns
    #    Values can be either date strings ("2022-07-20 00:00:00")
    #    or Excel serial numbers ("43805"), or invalid values ("0", "-", "NaN").
    # -----------------------------------------------------------
    def _parse_date_col(col_name: str, alias: str) -> pl.Expr:
        """Parse a date column that may contain date strings or Excel serial numbers."""
        return pl.coalesce(
            pl.col(col_name).cast(pl.Utf8).str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False),
            pl.lit("1899-12-30").str.to_date("%Y-%m-%d")
            + pl.duration(days=pl.col(col_name).cast(pl.Int64, strict=False)),
        ).alias(alias)

    def _is_invalid(col_name: str) -> pl.Expr:
        """Check if a column value is null, '0', '-', or 'NaN'."""
        return (
            pl.col(col_name).is_null()
            | (pl.col(col_name).cast(pl.Utf8).str.strip_chars() == "0")
            | (pl.col(col_name).cast(pl.Utf8).str.strip_chars() == "-")
            | (pl.col(col_name).cast(pl.Utf8).str.strip_chars() == "")
            | (pl.col(col_name).cast(pl.Utf8).str.to_uppercase() == "NAN")
        )

    # Parse all relevant date columns first
    input_df = input_df.with_columns(
        _parse_date_col("Vehicle_Manufacturing_date", "_veh_mfg_date"),
        _parse_date_col("Manufacturing_date_BIN", "_mfg_bin_date"),
        _parse_date_col("Delivery_date", "_delivery_date"),
        _parse_date_col("Delivery_date_BIN", "_delivery_bin_date"),
    )

    # assembly_date: Vehicle_Manufacturing_date
    # warranty_start_date: Manufacturing_date_BIN, fallback to Vehicle_Manufacturing_date if invalid
    # customer_delivery_date: Delivery_date_BIN, fallback to Delivery_date if invalid
    input_df = input_df.with_columns(
        pl.col("_veh_mfg_date").alias(Vehicle.assembly_date),
        pl.when(_is_invalid("Manufacturing_date_BIN"))
        .then(pl.col("_veh_mfg_date"))
        .otherwise(pl.col("_mfg_bin_date"))
        .alias(Vehicle.warranty_start_date),
        pl.when(_is_invalid("Delivery_date_BIN"))
        .then(pl.col("_delivery_date"))
        .otherwise(pl.col("_delivery_bin_date"))
        .alias(Vehicle.customer_delivery_date),
    )

    # -----------------------------------------------------------
    # 2. Derive model_year from assembly_date (year only, e.g. "2024")
    # -----------------------------------------------------------
    input_df = input_df.with_columns(
        pl.col("_veh_mfg_date").dt.year().cast(pl.Utf8).alias("_model_year"),
    )

    # -----------------------------------------------------------
    # 3. Deduplicate to 1 row per VIN
    #    Use first non-null values for each field.
    # -----------------------------------------------------------
    vehicle_deduped = input_df.group_by("VIN").agg(
        pl.col("_model_year").drop_nulls().first().alias(Vehicle.model_year),
        pl.col(Vehicle.assembly_date).drop_nulls().first(),
        pl.col(Vehicle.warranty_start_date).drop_nulls().first(),
        pl.col(Vehicle.customer_delivery_date).drop_nulls().first(),
        pl.col("Vehicle_project").drop_nulls().first(),
    )

    # -----------------------------------------------------------
    # 4. Final canonical Vehicle schema
    # -----------------------------------------------------------
    result = vehicle_deduped.select(
        pl.col("VIN").alias(Vehicle.vin),
        pl.col(Vehicle.model_year),
        pl.lit(None).cast(pl.Utf8).alias(Vehicle.model),
        pl.col(Vehicle.assembly_date),
        pl.col(Vehicle.warranty_start_date),
        pl.lit(None).cast(pl.Date).alias(Vehicle.sold_date),
        pl.col(Vehicle.customer_delivery_date),
        pl.lit(Customer.RSA).alias(Vehicle.customer_id),
        pl.col("Vehicle_project").alias(Vehicle.project),
    )

    output_dataset.write_table(result)
