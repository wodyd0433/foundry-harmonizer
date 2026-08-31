"""PAG DTC Table — explode DTC arrays from Common Table into individual rows."""

import polars as pl
from transforms.api import transform, Input, Output

from myproject.schemas.dtc import Dtc

from ._pk import pag_claim_pk_expr, pag_dtc_pk_expr


@transform.using(
    common=Input("ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357"),
    output=Output(
        "ri.foundry.main.dataset.121bc4bc-b8bb-4083-bda0-fdaa4b7c07da",
        checks=Dtc.checks(),
    ),
)
def compute(common, output):
    # 1. Load and filter rows with DTC data, then explode arrays
    # Common Table의 dtc_code / ecu / dtc_description은 원소 인덱스가 맞물린
    # 병렬 배열이므로 반드시 함께 explode해야 짝이 유지된다.
    # 이 데이터셋의 스키마 필드명은 Dtc.dtc이므로 읽자마자 이름을 맞춰 둔다.
    df = (
        common.polars(lazy=True)
        .select(
            "vin",
            "claimNo",
            "debit_note_number",
            pl.col("dtc_code").alias(Dtc.dtc),
            "ecu",
            "dtc_description",
        )
        .filter(pl.col(Dtc.dtc).is_not_null())
        .explode(Dtc.dtc, "ecu", "dtc_description")
        .filter(pl.col(Dtc.dtc).is_not_null())
    )

    # 2. Generate claim_pk — 규칙은 _pk 모듈이 소유한다 (PAG Warranty Claim과 동일)
    df = df.with_columns(
        pag_claim_pk_expr().alias(Dtc.claim_pk),
        pl.col("claimNo").alias(Dtc.claim_id),
    )

    # 3. Generate dtc_pk with sequential suffix per claim_pk
    #    Pattern: PAG-{vin}-{claimNo}-{debit_note_number}-{dtc}-{seq}
    df = df.with_columns(
        pl.cum_count("dtc").over(Dtc.claim_pk).cast(pl.Utf8).alias("_seq"),
    ).with_columns(
        pag_dtc_pk_expr(claim_pk_col=Dtc.claim_pk).alias(Dtc.dtc_pk),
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
