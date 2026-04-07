"""
Unified TFT_3 Data Mart
Combines 48V and C727 TFT_3 Data Mart datasets into a single dataset.
Both sources share the same schema (all String columns).
"""
from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing"
        "/Datasets/Customers/Ford/Unified/TFT_3/TFT_3 Data Mart",
    ),
    data_mart_48v=Input("ri.foundry.main.dataset.e58e0718-20cf-4b86-b239-20f156864958"),
    data_mart_c727=Input("ri.foundry.main.dataset.ec68698d-dd07-4d53-a92f-159176d64dd3"),
)
def compute(
    output_dataset: LightweightOutput,
    data_mart_48v: LightweightInput,
    data_mart_c727: LightweightInput,
):
    result = pl.concat(
        [data_mart_48v.polars(), data_mart_c727.polars()],
        how="diagonal_relaxed",
    )
    output_dataset.write_table(result)
