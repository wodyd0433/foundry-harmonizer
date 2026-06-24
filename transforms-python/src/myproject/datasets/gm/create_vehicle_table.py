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
    bolt_df = bolt_source.polars().select("vin", "model_year", "model")
    vitm_df = vitm_source.polars().select("vin", "model_year", "model")

    combined = pl.concat([bolt_df, vitm_df])
    combined = combined.filter(pl.col("vin").is_not_null())

    agg = combined.group_by("vin").agg(
        pl.col("model_year").drop_nulls().last(),
        pl.col("model").drop_nulls().last(),
    )

    result = agg.select(
        pl.col("vin"),
        pl.col("model_year").cast(pl.Utf8),  # source is Long; Vehicle schema expects Utf8
        pl.col("model"),
        pl.lit(None).cast(pl.Date).alias("assembly_date"),
        pl.lit(None).cast(pl.Date).alias("warranty_start_date"),
        pl.lit(None).cast(pl.Date).alias("sold_date"),
        pl.lit(None).cast(pl.Date).alias("customer_delivery_date"),
        pl.lit(Customer.GM).alias(Vehicle.customer_id),
        pl.lit(None).cast(pl.Utf8).alias(Vehicle.project),
    )

    output_dataset.write_table(result)
