import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.claim_extra_item import ClaimExtraItem


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.c1700814-b1ca-4d2e-a151-cf2f64a207b9", checks=ClaimExtraItem.checks()
    ),
    fca_dataset=Input("ri.foundry.main.dataset.4753359a-b1d9-43c8-8962-319303e0ac5b"),
    jlr_dataset=Input("/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/JLR/Harmonized/JLR Claim Extra Item"),
)
def compute(output_dataset: LightweightOutput, fca_dataset: LightweightInput, jlr_dataset: LightweightInput) -> None:
    result = pl.concat([fca_dataset.polars(), jlr_dataset.polars()]).cast(ClaimExtraItem.SCHEMA)
    output_dataset.write_table(result)
