import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.claim_labor_item import ClaimLaborItem


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.af76f944-d7e3-4349-9d11-8f1267bf60a3", checks=ClaimLaborItem.checks()
    ),
    fca_dataset=Input("ri.foundry.main.dataset.fa1c7c41-07d9-49cd-a0df-8f9eb93c4d49"),
    ford_dataset=Input("ri.foundry.main.dataset.814a0852-e1b0-478f-89b4-580ca1673dbb"),
    jlr_dataset=Input("/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/JLR/Harmonized/JLR Claim Labor Item"),
)
def compute(output_dataset: LightweightOutput, fca_dataset: LightweightInput, ford_dataset: LightweightInput, jlr_dataset: LightweightInput) -> None:
    result = pl.concat([fca_dataset.polars(), ford_dataset.polars(), jlr_dataset.polars()]).select(ClaimLaborItem.SCHEMA.names())
    output_dataset.write_table(result)
