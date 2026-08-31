import polars as pl
from transforms.api import transform, Input, Output

from myproject.schemas.dtc_code import DtcCode


@transform.using(
    common=Input("ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357"),
    output=Output(
        "ri.foundry.main.dataset.0f99d6f2-9959-49f5-8f05-bf3310d014b0",
        checks=DtcCode.checks(),
    ),
)
def compute(common, output):
    # 1. Extract aligned dtc/description/ecu arrays from common table, then explode
    df = (
        common.polars(lazy=True)
        .select("dtc_code", "dtc_description", "ecu")
        .filter(pl.col("dtc_code").is_not_null())
        .explode("dtc_code", "dtc_description", "ecu")
        .select(
            pl.col("dtc_code").alias(DtcCode.code_short),
            pl.col("dtc_description").alias(DtcCode.description),
            pl.col("ecu").alias(DtcCode.ecu),
        )
        .filter(pl.col(DtcCode.code_short).is_not_null())
        .unique(subset=[DtcCode.code_short])
    )

    # 2. Add columns not available in PAG data
    df = df.with_columns(
        pl.lit(None, dtype=pl.Utf8).alias(DtcCode.code_long),
        pl.lit(None, dtype=pl.Utf8).alias(DtcCode.failure_type),
    )

    # 3. Select final schema
    df = df.select(DtcCode.SCHEMA.names())

    output.write_table(df)
