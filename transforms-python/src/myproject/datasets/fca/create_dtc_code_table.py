"""Build FCA DTC Code table from the VSR DTC Summary (BPCM codes).

Maps VSR DTC Summary → DtcCode schema:
    dtc_code        → code_long   (full code, e.g. "P0607-00")
                    → code_short  (before '-', e.g. "P0607")
                    → failure_type (after '-', e.g. "00")
    dtc_description → description
    ecu_abbreviation→ ecu         (always "BPCM")
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from myproject.schemas.dtc_code import DtcCode

_BASE = "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/FCA"


@transform.using(
    output=Output(f"{_BASE}/RU DT WS/Harmonized/FCA DTC Code"),
    vsr_dtc=Input("ri.foundry.main.dataset.85c8155f-e159-4963-a7d7-1f429096aa5d"),
)
def compute(output: LightweightOutput, vsr_dtc: LightweightInput) -> None:
    df = (
        vsr_dtc.polars()
        .with_columns(
            pl.col("dtc_code").str.split("-").list.first().alias(DtcCode.code_short),
            pl.col("dtc_code").alias(DtcCode.code_long),
            pl.col("dtc_description").alias(DtcCode.description),
            pl.col("ecu_abbreviation").alias(DtcCode.ecu),
            pl.col("dtc_code").str.split("-").list.last().alias(DtcCode.failure_type),
        )
        .select(DtcCode.SCHEMA.names())
        # Deduplicate by code_short, prioritizing rows where ecu == "BPCM"
        .sort(
            DtcCode.code_short,
            pl.col(DtcCode.ecu).eq(pl.lit("BPCM")).cast(pl.Int8),
            descending=[False, True],
        )
        .unique(subset=[DtcCode.code_short], keep="first")
    )
    output.write_table(df)
