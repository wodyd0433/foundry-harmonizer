"""GM Vehicle — Unified vehicle table from BOLT + VITM invoices + Recall datasets.

Combines all VINs from invoice and recall sources and deduplicates by VIN (PK).
No project-specific exclusions needed — all GM vehicles are included.
"""
import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.vehicle import Vehicle
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output("ri.foundry.main.dataset.97c3882e-59b4-43ef-b126-f242a87a458e", checks=Vehicle.checks()),
    bolt_source=Input("ri.foundry.main.dataset.59379cf6-d8fa-4faf-9bb9-d777d75df815"),  # Bolt Invoice-QDAP Join
    vitm_source=Input("ri.foundry.main.dataset.a8b4f52c-9124-4d65-80e6-f8250d8c3fd7"),  # VITM Invoice-QDAP Join
    e101a_source=Input("ri.foundry.main.dataset.28fcc50d-a31d-4c4a-9fa2-446c7e62ab57"),  # E101A Invoice-QDAP Join
    recall_battery=Input("ri.foundry.main.dataset.86e92046-9448-4a98-a4dd-9b0fd892b3c7"),  # Bolt Recall Battery Part Replacement Normalized
    recall_dealer=Input("ri.foundry.main.dataset.21a6149e-291a-453d-bd5b-f03360d6d38f"),  # Bolt Recall Dealership Costs Normalized
)
def compute(output_dataset, bolt_source, vitm_source, e101a_source, recall_battery, recall_dealer):
    # Both BOLT and VITM sources use lowercase column names; model_year is Long.
    bolt_df = bolt_source.polars().select(
        "vin", "model_year", "model", "build_date", "warranty_end_date", "warranty_duration_days",
    )
    vitm_df = vitm_source.polars().select(
        "vin", "model_year", "model", "build_date", "warranty_end_date", "warranty_duration_days",
    )

    # E101A: different column names, no warranty_end_date/warranty_duration_days
    e101a_raw = e101a_source.polars()
    build_date_col = "qdap_build_date" if "qdap_build_date" in e101a_raw.columns else "veh_build_date"
    e101a_df = e101a_raw.select(
        pl.col("vin"),
        pl.col("model_year"),
        pl.col("model"),
        pl.col(build_date_col).cast(pl.Utf8).str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False).alias("build_date"),
        pl.lit(None).cast(pl.Date).alias("warranty_end_date"),
        pl.lit(None).cast(pl.Int64).alias("warranty_duration_days"),
    )

    # Recall datasets: only have vin, model_year, model — no build_date/warranty fields.
    # These capture VINs that exist in recall/field-action data but not in the invoice sources.
    recall_battery_df = recall_battery.polars().select(
        pl.col("vin"),
        pl.col("model_year"),
        pl.col("model"),
        pl.lit(None).cast(pl.Date).alias("build_date"),
        pl.lit(None).cast(pl.Date).alias("warranty_end_date"),
        pl.lit(None).cast(pl.Int64).alias("warranty_duration_days"),
    )
    recall_dealer_df = recall_dealer.polars().select(
        pl.col("vin"),
        pl.col("model_year"),
        pl.col("model"),
        pl.lit(None).cast(pl.Date).alias("build_date"),
        pl.lit(None).cast(pl.Date).alias("warranty_end_date"),
        pl.lit(None).cast(pl.Int64).alias("warranty_duration_days"),
    )

    combined = pl.concat([bolt_df, vitm_df, e101a_df, recall_battery_df, recall_dealer_df])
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
