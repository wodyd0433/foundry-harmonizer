"""
Unified GSAR Claim Info JSON
Combines 48V and C727 GSAR Claim Info JSON datasets into a single dataset.
Both sources share the same schema (all String columns).
"""
from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing"
        "/Datasets/Customers/Ford/Unified/GSAR/GSAR Claim Info JSON",
    ),
    claim_info_48v=Input("ri.foundry.main.dataset.678b5fe5-c733-4643-ace9-302fd2e6cc22"),
    claim_info_c727=Input("ri.foundry.main.dataset.26e5519e-187e-4782-a5f4-1bf80a342ff6"),
)
def compute(
    output_dataset: LightweightOutput,
    claim_info_48v: LightweightInput,
    claim_info_c727: LightweightInput,
):
    result = pl.concat(
        [claim_info_48v.polars(), claim_info_c727.polars()],
        how="diagonal_relaxed",
    )
    output_dataset.write_table(result)
