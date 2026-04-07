"""
Unified TFT_1 Ford Cost Table
Combines 48V and C727 TFT_1 Ford Cost Table datasets into a single dataset.
Both sources share the same schema (all String columns).
"""
from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing"
        "/Datasets/Customers/Ford/Unified/TFT_1/TFT_1 Ford Cost Table",
    ),
    cost_table_48v=Input("ri.foundry.main.dataset.1574d1fe-d0bb-499f-adc2-d429ba51778a"),
    cost_table_c727=Input("ri.foundry.main.dataset.f9322af6-d801-4b35-9ee4-a519f5d2fc6e"),
)
def compute(
    output_dataset: LightweightOutput,
    cost_table_48v: LightweightInput,
    cost_table_c727: LightweightInput,
):
    result = pl.concat(
        [cost_table_48v.polars(), cost_table_c727.polars()],
        how="diagonal_relaxed",
    )
    output_dataset.write_table(result)
