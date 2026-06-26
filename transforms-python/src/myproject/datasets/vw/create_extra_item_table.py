"""VW Claim Extra Item — 1 row per VW Harmonized line with extra_cost info.

VW Harmonized 의 ``extra_cost`` (post-TF, = raw `Nebenkosten`) 가 ``0`` 이 아닌
행만 projection. (0 인 행은 의미있는 extra 청구가 없음.)

VW raw 에는 별도의 ``extra_code`` (extra 비용 종류 구분 코드) 가 없으므로 PSA
컨벤션의 ``"OTHER"`` literal 을 채택 — schema 의 ``extra_code`` non-null 체크를
만족하기 위한 합성값.
"""

import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ...schemas.claim_extra_item import ClaimExtraItem
from ...schemas.customer import Customer
from . import _constants as C


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
        "Datasets/Customers/VW/02. Field Action_Specific/Harmonized/VW Claim Extra Item",
        checks=ClaimExtraItem.checks(),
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
            & (pl.col("extra_cost") != 0)
        )
        .with_columns(
            C.claim_pk_expr().alias("_claim_pk"),
            C.line_seq_pk_expr().alias("_line_pk"),
            (pl.col("tf").cast(pl.Float64).abs() / 100.0).alias("_tf_decimal"),
            pl.col("project").alias("_project"),
        )
        .select(
            # item PK 는 라인 고유 키(_line_pk)+suffix (claim_pk 는 claim 단위라 라인 중복)
            (pl.col("_line_pk") + pl.lit("-EXTRA")).alias(
                ClaimExtraItem.claim_extra_item_pk
            ),
            pl.col("_claim_pk").alias(ClaimExtraItem.claim_pk),
            pl.col("vin").alias(ClaimExtraItem.vin),
            pl.lit(Customer.VW).alias(ClaimExtraItem.customer_id),
            pl.lit(C.EXTRA_CODE).alias(ClaimExtraItem.extra_code),
            pl.lit(None, dtype=pl.Utf8).alias(ClaimExtraItem.extra_description),
            pl.col("extra_cost_tf100").alias(ClaimExtraItem.extra_cost),
            pl.lit(C.DEFAULT_CURRENCY).alias(ClaimExtraItem.currency_code),
            fx.alias(ClaimExtraItem.exchange_rate_to_usd),
            (pl.col("extra_cost_tf100") * fx).alias(ClaimExtraItem.extra_cost_usd),
            pl.lit(None, dtype=pl.Date).alias(ClaimExtraItem.paid_date),
            pl.col("_tf_decimal").alias(ClaimExtraItem.technical_factor),
            pl.col("extra_cost").alias(ClaimExtraItem.extra_cost_tf),
            (pl.col("extra_cost") * fx).alias(ClaimExtraItem.extra_cost_usd_tf),
            pl.col("_project").alias(ClaimExtraItem.project),
            pl.lit(C.COMPONENT).alias(ClaimExtraItem.component),
        )
        .collect()
    )

    output_dataset.write_table(result)
