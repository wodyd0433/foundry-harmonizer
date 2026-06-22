"""PAG DTC Table — explode DTC arrays from Common Table into individual rows."""

import polars as pl
from transforms.api import transform, Input, Output

from myproject.schemas.dtc import Dtc


@transform.using(
    common=Input("ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357"),
    output=Output(
        "ri.foundry.main.dataset.121bc4bc-b8bb-4083-bda0-fdaa4b7c07da",
        checks=Dtc.checks(),
    ),
)
def compute(common, output):
    # 1. Load and filter rows with DTC data, then explode arrays
    df = (
        common.polars(lazy=True)
        .select("vin", "claimNo", "debit_note_number", "dtc", "ecu", "dtc_description")
        .filter(pl.col("dtc").is_not_null())
        .explode("dtc", "ecu", "dtc_description")
        .filter(pl.col("dtc").is_not_null())
    )

    # 2. Generate claim_pk (same pattern as PAG Warranty Claim)
    df = df.with_columns(
        (
            pl.lit("PAG-")
            + pl.when(pl.col("vin").is_not_null()).then(pl.col("vin")).otherwise(pl.lit("NoVIN"))
            + pl.lit("-")
            + pl.col("claimNo").fill_null("")
            + pl.lit("-")
            + pl.col("debit_note_number").fill_null("")
        ).alias(Dtc.claim_pk),
        pl.col("claimNo").alias(Dtc.claim_id),
    )

    # 3. Generate dtc_pk with sequential suffix per claim_pk
    #    Pattern: PAG-{vin}-{claimNo}-{debit_note_number}-{dtc}-{seq}
    df = df.with_columns(
        pl.cum_count("dtc").over(Dtc.claim_pk).cast(pl.Utf8).alias("_seq"),
    ).with_columns(
        (
            pl.col(Dtc.claim_pk)
            + pl.lit("-")
            + pl.col("dtc").fill_null("")
            + pl.lit("-")
            + pl.col("_seq")
        ).alias(Dtc.dtc_pk),
    )

    # 4. Select final schema
    df = df.select(
        Dtc.dtc_pk,
        Dtc.claim_pk,
        pl.col("vin").alias(Dtc.vin),
        Dtc.claim_id,
        pl.col("dtc").alias(Dtc.dtc),
        pl.col("ecu").alias(Dtc.ecu),
        pl.col("dtc_description").alias(Dtc.description),
    )

    output.write_table(df)
