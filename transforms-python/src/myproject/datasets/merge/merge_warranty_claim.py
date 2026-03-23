import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.warranty_claim import WarrantyClaim


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.2a81761b-38d7-4f71-9a7c-c2a778bc8d9d", checks=WarrantyClaim.checks()
    ),
    fca_dataset=Input("ri.foundry.main.dataset.5b89166e-09c8-469f-b507-2bcb59962c9e"),
)
def compute(output_dataset: LightweightOutput, fca_dataset: LightweightInput) -> None:
    result = pl.concat([fca_dataset.polars()]).cast(WarrantyClaim.SCHEMA)
    output_dataset.write_table(result)
