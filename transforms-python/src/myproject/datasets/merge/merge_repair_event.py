import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.repair_event import RepairEvent


@transform.using(
    output_dataset=Output("ri.foundry.main.dataset.916bb95a-0658-4ec6-91c2-299b081e3f8c", checks=RepairEvent.checks()),
    fca_dataset=Input("ri.foundry.main.dataset.c8625903-0d5d-4905-8c9f-cda745887282"),
    ford_dataset=Input("ri.foundry.main.dataset.ca568ac5-f7c9-43f9-af3c-d66ff558ccf0"),
    jlr_dataset=Input("/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/JLR/Harmonized/JLR Repair Event"),
)
def compute(
    output_dataset: LightweightOutput,
    fca_dataset: LightweightInput,
    ford_dataset: LightweightInput,
    jlr_dataset: LightweightInput,
) -> None:
    result = pl.concat([fca_dataset.polars(), ford_dataset.polars(), jlr_dataset.polars()], how="align")
    result = result.with_columns(
        (pl.col("vin") + pl.lit(" (") + pl.col("repair_date").cast(pl.Utf8) + pl.lit(")")).alias("title")
    )
    result = result.cast(RepairEvent.SCHEMA)
    output_dataset.write_table(result)
