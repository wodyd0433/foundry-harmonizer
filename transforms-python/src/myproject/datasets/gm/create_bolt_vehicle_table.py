"""GM Bolt Vehicle — Build vehicle table from Bolt Processed Verbatim."""
import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.vehicle import Vehicle


_INPUT_RID = "ri.foundry.main.dataset.4cd837f2-3c0e-4441-95ed-645ecb948705"
_OUTPUT_RID = "ri.foundry.main.dataset.ab1284c6-a2ab-4d32-a582-0f5fae36722e"


@transform.using(
    output_dataset=Output(_OUTPUT_RID, checks=Vehicle.checks()),
    source=Input(_INPUT_RID),
)
def compute(output_dataset, source):
    df = source.polars()

    df = df.filter(pl.col("VIN").is_not_null())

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
