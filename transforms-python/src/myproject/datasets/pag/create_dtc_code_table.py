import polars as pl
from transforms.api import transform, Input, Output

from myproject.schemas.dtc_code import DtcCode


@transform.using(
    # PAG Fault Codes — per-claim fault code records with ECU and description
    pag_fault_codes=Input("ri.foundry.main.dataset.9065ddc3-42ac-4738-9b92-fc5b14a65db1"),
    output=Output(
        "ri.foundry.main.dataset.0f99d6f2-9959-49f5-8f05-bf3310d014b0",
        checks=DtcCode.checks(),
    ),
)
def compute(pag_fault_codes, output):
    # 1. Deduplicate by troubleCode
    result = (
        pag_fault_codes.polars(lazy=True)
        .select(
            pl.col("troubleCode").alias(DtcCode.code_short),
            pl.col("description").alias(DtcCode.description),
            pl.col("ecu").alias(DtcCode.ecu),
        )
        .filter(pl.col(DtcCode.code_short).is_not_null())
        .unique(subset=[DtcCode.code_short])
    )

    # 2. Add columns not available in PAG data
    result = result.with_columns(
        pl.lit(None, dtype=pl.Utf8).alias(DtcCode.code_long),
        pl.lit(None, dtype=pl.Utf8).alias(DtcCode.failure_type),
    )

    # 3. Select final schema
    result = result.select(DtcCode.SCHEMA.names())

    output.write_table(result)
