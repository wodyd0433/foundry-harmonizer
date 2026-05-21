"""GM Bolt Vehicle — Build vehicle table from Bolt Processed Verbatim.

NOTE: Temporarily excludes Volt D2 vehicles (VIN prefix 1G1R) that were
misclassified under the BOLT invoice. These 11 VINs belong to VITM.
Pending CS confirmation for permanent resolution.
"""
import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.vehicle import Vehicle

# Volt VIN prefixes that should NOT be in Bolt Vehicle (PHEV, P2.7 platform)
_VOLT_VIN_PREFIX = "1G1R"


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.a45e1b2c-0189-42c9-9728-c44029738f86",
        checks=Vehicle.checks(),
    ),
    source=Input("ri.foundry.main.dataset.4cd837f2-3c0e-4441-95ed-645ecb948705"),
)
def compute(output_dataset, source):
    df = source.polars()

    df = df.filter(pl.col("VIN").is_not_null())

    # Exclude misclassified Volt D2 VINs (temporary fix pending CS resolution)
    df = df.filter(~pl.col("VIN").str.starts_with(_VOLT_VIN_PREFIX))

    agg = df.group_by("VIN").agg(
        pl.col("Model_Year").drop_nulls().last(),
        pl.col("Model").drop_nulls().last(),
    )

    # GM Bolt에는 assembly_date, warranty_start_date 등이 없으므로 null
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
