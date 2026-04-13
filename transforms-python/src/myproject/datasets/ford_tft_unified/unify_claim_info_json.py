"""
Unified GSAR Claim Info JSON

The 48V GSAR downloader now fetches claim info for ALL Ford projects
(48V + C727) in a single pass, so the 48V dataset already contains
the complete data.  No separate C727 concat is needed anymore.

Previously this transform combined two inputs:
  - claim_info_48v  (48V only)
  - claim_info_c727 (C727 only — DEPRECATED dataset)

After the Ford pipeline architecture cleanup the C727-specific GSAR
dataset is deprecated and all data flows through the unified 48V
downloader.  This transform now simply passes through the 48V dataset.
"""
from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing"
        "/Datasets/Customers/Ford/Unified/GSAR/GSAR Claim Info JSON",
    ),
    claim_info_48v=Input("ri.foundry.main.dataset.678b5fe5-c733-4643-ace9-302fd2e6cc22"),
)
def compute(
    output_dataset: LightweightOutput,
    claim_info_48v: LightweightInput,
):
    output_dataset.write_table(claim_info_48v.polars())
