import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.claim_labor_item import ClaimLaborItem


@transform.using(
    output_dataset=Output("ri.foundry.main.dataset.60126a64-6925-4fd5-a9c5-17d8978054d0", checks=ClaimLaborItem.checks()),
    fca_dataset=Input("ri.foundry.main.dataset.af76f944-d7e3-4349-9d11-8f1267bf60a3"),
)
def compute(output_dataset: LightweightOutput, fca_dataset: LightweightInput) -> None:
    result = pl.concat([fca_dataset.polars()])
    output_dataset.write_table(result)
