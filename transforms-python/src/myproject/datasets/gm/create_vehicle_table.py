"""GM Vehicle — Unified vehicle table from BOLT + VITM invoices.

Combines all VINs from both invoice sources and deduplicates by VIN (PK).
No project-specific exclusions needed — all GM vehicles are included.
"""
import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.vehicle import Vehicle


_OUTPUT_RID = "ri.foundry.main.dataset.97c3882e-59b4-43ef-b126-f242a87a458e"

_BOLT_SOURCE_RID = "ri.foundry.main.dataset.4cd837f2-3c0e-4441-95ed-645ecb948705"
_VITM_SOURCE_RID = "ri.foundry.main.dataset.2dd49e84-f5b1-40ae-ae10-c1ad231c51c8"


@transform.using(
    output_dataset=Output(_OUTPUT_RID, checks=Vehicle.checks()),
    bolt_source=Input(_BOLT_SOURCE_RID),
    vitm_source=Input(_VITM_SOURCE_RID),
)
def compute(output_dataset, bolt_source, vitm_source):
    bolt_df = bolt_source.polars().select("VIN", "Model_Year", "Model")
    vitm_df = vitm_source.polars().select("VIN", "Model_Year", "Model")

    combined = pl.concat([bolt_df, vitm_df])
    combined = combined.filter(pl.col("VIN").is_not_null())

    agg = combined.group_by("VIN").agg(
        pl.col("Model_Year").drop_nulls().last(),
        pl.col("Model").drop_nulls().last(),
    )

    result = agg.select(
        pl.col("VIN").alias("vin"),
        pl.col("Model_Year").alias("model_year"),
        pl.col("Model").alias("model"),
        pl.lit(None).cast(pl.Date).alias("assembly_date"),
        pl.lit(None).cast(pl.Date).alias("warranty_start_date"),
        pl.lit(None).cast(pl.Date).alias("sold_date"),
        pl.lit(None).cast(pl.Date).alias("customer_delivery_date"),
    )

    output_dataset.write_table(result)
