import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.claim_part_item import ClaimPartItem


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.cc97ce1a-a227-4dc0-b9e1-7b4516607bea", checks=ClaimPartItem.checks()
    ),
    fca_dataset=Input("ri.foundry.main.dataset.4899a0c7-5f09-401a-9852-2f0e656eaf26"),
    ford_dataset=Input("ri.foundry.main.dataset.132ea433-428f-49c7-b6f7-768759cea35f"),
    jlr_dataset=Input("/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/JLR/Harmonized/JLR Claim Part Item"),
)
def compute(output_dataset: LightweightOutput, fca_dataset: LightweightInput, ford_dataset: LightweightInput, jlr_dataset: LightweightInput) -> None:
    result = pl.concat([fca_dataset.polars(), ford_dataset.polars(), jlr_dataset.polars()])
    output_dataset.write_table(result)
