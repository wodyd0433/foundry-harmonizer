"""GM VITM Vehicle — Build vehicle table from VITM Warranty Invoice Processed."""
import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.vehicle import Vehicle


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.de723958-3fc5-4b14-857d-122f68b9c41a",
        checks=Vehicle.checks(),
    ),
    source=Input("ri.foundry.main.dataset.2dd49e84-f5b1-40ae-ae10-c1ad231c51c8"),
)
def compute(output_dataset, source):
    df = source.polars()

    df = df.filter(pl.col("VIN").is_not_null())

    agg = df.group_by("VIN").agg(
        pl.col("Model_Year").drop_nulls().last(),
        pl.col("Model").drop_nulls().last(),
    )

    # GM VITM에는 assembly_date, warranty_start_date 등이 없으므로 null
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
