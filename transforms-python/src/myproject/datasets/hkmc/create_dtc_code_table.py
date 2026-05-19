"""HKMC DTC Code harmonization.

Extracts unique DTC codes from the HKMC intermediate dataset
(dtc1, dtc2, dtc3 columns) to produce the common DtcCode schema.

Only standard OBD-II codes are included (length >= 5, starting with P/B/C/U).
Noise values such as 'NODTC', 'NA', single characters, etc. are excluded.
"""
from transforms.api import transform, Input, Output, LightweightInput, LightweightOutput
import polars as pl

from ...schemas.dtc_code import DtcCode

# Valid DTC code prefixes (SAE J2012 standard)
_VALID_DTC_PREFIXES = ("P", "B", "C", "U")
_EXCLUDED_CODES = {"NODTC", "NA"}


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/HKMC/Harmonized/HKMC DTC Code",
        checks=DtcCode.checks(),
    ),
    hkmc_intermediate=Input("ri.foundry.main.dataset.3cc69160-e246-453d-bc38-835ad842fb0f"),
)
def compute(
    output_dataset: LightweightOutput,
    hkmc_intermediate: LightweightInput,
):
    df = hkmc_intermediate.polars()

    # Unpivot dtc1, dtc2, dtc3 into a single column
    dtc_codes = pl.concat([
        df.select(pl.col("dtc1").alias("code")),
        df.select(pl.col("dtc2").alias("code")),
        df.select(pl.col("dtc3").alias("code")),
    ])

    # Filter out nulls and empty strings
    dtc_codes = dtc_codes.filter(
        pl.col("code").is_not_null() & (pl.col("code") != "")
    )

    # Filter valid DTC codes:
    # 1. Must be at least 5 characters (standard OBD-II format: Pxxxx)
    # 2. Must start with a valid prefix (P, B, C, U)
    # 3. Must not be in the exclusion list
    dtc_codes = dtc_codes.filter(
        (pl.col("code").str.len_chars() >= 5)
        & (
            pl.col("code").str.starts_with("P")
            | pl.col("code").str.starts_with("B")
            | pl.col("code").str.starts_with("C")
            | pl.col("code").str.starts_with("U")
        )
        & (~pl.col("code").is_in(list(_EXCLUDED_CODES)))
    )

    # Deduplicate and sort
    dtc_codes = dtc_codes.unique(subset=["code"]).sort("code")

    # Map to DtcCode schema
    result = dtc_codes.select(
        pl.col("code").alias(DtcCode.code_short),
        pl.lit(None).cast(pl.Utf8).alias(DtcCode.code_long),
        pl.lit(None).cast(pl.Utf8).alias(DtcCode.description),
        pl.lit(None).cast(pl.Utf8).alias(DtcCode.ecu),
        pl.lit(None).cast(pl.Utf8).alias(DtcCode.failure_type),
    )

    output_dataset.write_table(result)
