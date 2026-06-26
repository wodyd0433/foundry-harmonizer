"""VW Claim Part Item — 1 row per VW Harmonized line with a mounted part.

각 VW Harmonized row 가 부품 정보 (``mounted_part``) 를 갖는 경우 1개의
ClaimPartItem 행으로 projection. part_cost / part_qty 가 0 인 행도 포함 (정의서
Validation #10 / #11 의 검사 대상이 되어야 함).

[TF 변환]
- VW Harmonized 의 ``tf`` 는 백분율 (예: 97). schema 는 decimal (0~1) 사용.
- ``abs(tf) / 100`` 로 변환 (reversal 행 cost / TF 처리와 일관성).
"""

import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ...schemas.claim_part_item import ClaimPartItem
from ...schemas.customer import Customer
from . import _constants as C


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
        "Datasets/Customers/VW/02. Field Action_Specific/Harmonized/VW Claim Part Item",
        checks=ClaimPartItem.checks(),
    ),
    vw_harmonized=Input(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
        "Datasets/Customers/VW/02. Field Action_Specific/Harmonized/VW Harmonized"
    ),
    module_pn_master=Input(C.MODULE_PN_MASTER_PATH),
)
def compute(
    output_dataset: LightweightOutput,
    vw_harmonized: LightweightInput,
    module_pn_master: LightweightInput,
) -> None:
    fx = pl.lit(C.DEFAULT_EXCHANGE_RATE_TO_USD)

    # PK 는 모든 item transform 에서 동일 source row 가 같은 값을 갖도록 filter
    # 이전에 부여 (create_warranty_table.py 의 동일 패턴 참조).
    result = (
        C.apply_project_mapping(
            C.add_pk_columns(vw_harmonized.polars(lazy=True)),
            module_pn_master.polars(lazy=True),
        )
        .filter(
            pl.col("vin").is_not_null()
            & pl.col("repair_date").is_not_null()
            & pl.col("mounted_part").is_not_null()
        )
        .with_columns(
            C.claim_pk_expr().alias("_claim_pk"),
            C.line_seq_pk_expr().alias("_line_pk"),
            (pl.col("tf").cast(pl.Float64).abs() / 100.0).alias("_tf_decimal"),
            pl.col("project").alias("_project"),
        )
        .select(
            # item PK 는 라인 고유 키(_line_pk)+suffix. claim_pk 는 claim 단위(대리점)라
            # 한 claim 안에서 라인마다 중복되므로 item PK 로 쓸 수 없음.
            (pl.col("_line_pk") + pl.lit("-PART")).alias(
                ClaimPartItem.claim_part_item_pk
            ),
            pl.col("_claim_pk").alias(ClaimPartItem.claim_pk),
            pl.col("vin").alias(ClaimPartItem.vin),
            pl.lit(Customer.VW).alias(ClaimPartItem.customer_id),
            pl.col("mounted_part").alias(ClaimPartItem.part_number),
            # VW Harmonized 에 부품 설명 컬럼 없음 (raw 의 Teilebezeichnung 은
            # 향후 Downloader 보강 시 채울 수 있음).
            pl.lit(None, dtype=pl.Utf8).alias(ClaimPartItem.part_description),
            pl.col("part_qty").alias(ClaimPartItem.quantity),
            pl.col("part_cost_tf100").alias(ClaimPartItem.part_cost),
            pl.lit(C.DEFAULT_CURRENCY).alias(ClaimPartItem.currency_code),
            fx.alias(ClaimPartItem.exchange_rate_to_usd),
            (pl.col("part_cost_tf100") * fx).alias(ClaimPartItem.part_cost_usd),
            # VW Harmonized 에 invoice_date 없음 → paid_date null
            pl.lit(None, dtype=pl.Date).alias(ClaimPartItem.paid_date),
            pl.col("_tf_decimal").alias(ClaimPartItem.technical_factor),
            pl.col("part_cost").alias(ClaimPartItem.part_cost_tf),
            (pl.col("part_cost") * fx).alias(ClaimPartItem.part_cost_usd_tf),
            pl.col("_project").alias(ClaimPartItem.project),
            pl.lit(C.COMPONENT).alias(ClaimPartItem.component),
        )
        .collect()
    )

    output_dataset.write_table(result)
