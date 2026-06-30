"""GM Vehicle — Unified vehicle table from BOLT + VITM invoices.

Combines all VINs from both invoice sources and deduplicates by VIN (PK).
No project-specific exclusions needed — all GM vehicles are included.
"""
import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.vehicle import Vehicle
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output("ri.foundry.main.dataset.97c3882e-59b4-43ef-b126-f242a87a458e", checks=Vehicle.checks()),
    bolt_source=Input("ri.foundry.main.dataset.4cd837f2-3c0e-4441-95ed-645ecb948705"),
    vitm_source=Input("ri.foundry.main.dataset.2dd49e84-f5b1-40ae-ae10-c1ad231c51c8"),
)
def compute(output_dataset, bolt_source, vitm_source):
    # Both BOLT and VITM sources use lowercase column names; model_year is Long.
    bolt_df = bolt_source.polars().select(
        "vin", "model_year", "model", "build_date", "warranty_end_date", "warranty_duration_days",
    )
    vitm_df = vitm_source.polars().select(
        "vin", "model_year", "model", "build_date", "warranty_end_date", "warranty_duration_days",
    )

    combined = pl.concat([bolt_df, vitm_df])
    combined = combined.filter(pl.col("vin").is_not_null())

    # Derive warranty_start_date = warranty_end_date - warranty_duration_days.
    # VITM rows can represent replacement component warranties (not the original vehicle warranty),
    # so we take the MIN across all rows per VIN to capture the earliest (original) warranty start.
    combined = combined.with_columns(
        (
            pl.col("warranty_end_date") - pl.duration(days=pl.col("warranty_duration_days").cast(pl.Int64))
        ).alias("_warranty_start_date"),
    )

    agg = combined.group_by("vin").agg(
        pl.col("model_year").drop_nulls().last(),
        pl.col("model").drop_nulls().last(),
        pl.col("build_date").drop_nulls().first().alias(Vehicle.assembly_date),
        pl.col("_warranty_start_date").drop_nulls().min().alias(Vehicle.warranty_start_date),
    )

    result = agg.select(
        pl.col("vin"),
        pl.col("model_year").cast(pl.Utf8),  # source is Long; Vehicle schema expects Utf8
        pl.col("model"),
        pl.col(Vehicle.assembly_date),
        pl.col(Vehicle.warranty_start_date),
        pl.lit(None).cast(pl.Date).alias("sold_date"),
        pl.lit(None).cast(pl.Date).alias("customer_delivery_date"),
        pl.lit(Customer.GM).alias(Vehicle.customer_id),
        pl.lit(None).cast(pl.Utf8).alias(Vehicle.project),
    )

    # Sanity check: warranty_start_date must be within 5 years of assembly_date.
    # VITM rows sometimes only contain component replacement warranty records — in those
    # cases the derived warranty_start can land far in the future (e.g. 2031 for a 2018
    # vehicle). Null these out rather than propagating bad data.
    result = result.with_columns(
        pl.when(
            pl.col(Vehicle.warranty_start_date).is_not_null()
            & pl.col(Vehicle.assembly_date).is_not_null()
            & (pl.col(Vehicle.warranty_start_date) <= pl.col(Vehicle.assembly_date) + pl.duration(days=1825))
        )
        .then(pl.col(Vehicle.warranty_start_date))
        .otherwise(pl.lit(None, dtype=pl.Date))
        .alias(Vehicle.warranty_start_date)
    )

    output_dataset.write_table(result)
