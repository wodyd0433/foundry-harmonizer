"""
Unified TFT_1 Ford Basic Info
Combines 48V and C727 TFT_1 Ford Basic Info datasets into a single dataset.

Type differences handled:
  - C727 has Invoice_Date and Invoice_Id as INTEGER; 48V has them as STRING.
  - Both are cast to STRING (Utf8) before concatenation.
"""
from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing"
        "/Datasets/Customers/Ford/Unified/TFT_1/TFT_1 Ford Basic Info",
    ),
    basic_info_48v=Input("ri.foundry.main.dataset.eace898a-5260-481c-ba9a-4a178b0b3265"),
    basic_info_c727=Input("ri.foundry.main.dataset.be51093d-cbb6-4ed2-ae17-3fdc6be089c6"),
)
def compute(
    output_dataset: LightweightOutput,
    basic_info_48v: LightweightInput,
    basic_info_c727: LightweightInput,
):
    df_48v = basic_info_48v.polars()
    df_c727 = basic_info_c727.polars().with_columns(
        pl.col("Invoice_Date").cast(pl.Utf8),
        pl.col("Invoice_Id").cast(pl.Utf8),
    )

    result = pl.concat([df_48v, df_c727], how="diagonal_relaxed")
    output_dataset.write_table(result)
