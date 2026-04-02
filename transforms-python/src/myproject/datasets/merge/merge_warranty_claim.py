import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.warranty_claim import WarrantyClaim


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.2a81761b-38d7-4f71-9a7c-c2a778bc8d9d", checks=WarrantyClaim.checks()
    ),
    fca_dataset=Input("ri.foundry.main.dataset.5b89166e-09c8-469f-b507-2bcb59962c9e"),
    ford_dataset=Input("ri.foundry.main.dataset.3e261f0c-354d-471f-82be-129b4cb454d4"),
    jlr_dataset=Input("/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/JLR/Harmonized/JLR Warranty Claim"),
)
def compute(output_dataset: LightweightOutput, fca_dataset: LightweightInput, ford_dataset: LightweightInput, jlr_dataset: LightweightInput) -> None:
    result = pl.concat([fca_dataset.polars(), ford_dataset.polars(), jlr_dataset.polars()]).cast(WarrantyClaim.SCHEMA)
    output_dataset.write_table(result)
