"""VW FG Claim Extra Item — VW Claims Initial → 표준 ClaimExtraItem 스키마.

additional_cost > 0 인 행만 추출. freight_cost 는 별도 행으로 분리하지 않고
additional_cost 에 포함된 것으로 간주.
엔진: Lightweight (Polars). Rule D-1.
"""
import polars as pl
from transforms.api import transform, Input, Output

from myproject.datasets.vw.vw_fg import _constants as C
from myproject.schemas.claim_extra_item import ClaimExtraItem


@transform.using(
    source=Input(C.VW_CLAIMS_INITIAL_RID),
    output=Output(C.OUTPUT_CLAIM_EXTRA_ITEM, checks=ClaimExtraItem.checks("VW FG")),
)
def compute(source, output):
    df = source.polars(lazy=True)

    # 중복 제거 + null VIN/repair_date 필터 + Credit 인보이스 제외
    df = df.unique().filter(
        pl.col("vin").is_not_null()
        & (pl.col("vin") != "")
        & pl.col("repair_date").is_not_null()
        & (pl.col("invoice_type") == C.DEBIT_INVOICE_TYPE)
    )

    # additional_cost > 0 인 행만 (extra cost 가 있는 행)
    df = df.filter(
        pl.col("additional_cost_before_tf").is_not_null()
        & (pl.col("additional_cost_before_tf").abs() > 0)
    )

    # customer_id 사전 계산 (PK 함수가 pl.col("customer_id") 를 참조)
    df = df.with_columns(C.customer_id_expr().alias("customer_id"))

    result = df.select(
        C.line_item_pk_expr("EXTRA").alias(ClaimExtraItem.claim_extra_item_pk),
        C.claim_pk_expr().alias(ClaimExtraItem.claim_pk),
        pl.col("vin").alias(ClaimExtraItem.vin),
        pl.col("customer_id").alias(ClaimExtraItem.customer_id),
        # Extra 식별
        pl.lit(C.EXTRA_CODE).alias(ClaimExtraItem.extra_code),
        pl.lit("Additional Cost").alias(ClaimExtraItem.extra_description),
        # 비용
        pl.col("additional_cost_before_tf").alias(ClaimExtraItem.extra_cost),
        pl.col("currency").alias(ClaimExtraItem.currency_code),
        pl.col("exchange_rate").alias(ClaimExtraItem.exchange_rate_to_usd),
        pl.col("additional_cost_before_tf_usd").alias(ClaimExtraItem.extra_cost_usd),
        # TF 적용
        pl.col("technical_factor").alias(ClaimExtraItem.technical_factor),
        pl.col("additional_cost_tf").alias(ClaimExtraItem.extra_cost_tf),
        pl.col("additional_cost_tf_usd").alias(ClaimExtraItem.extra_cost_usd_tf),
        # 날짜/프로젝트
        pl.col("invoice_date").alias(ClaimExtraItem.paid_date),
        pl.col("project").alias(ClaimExtraItem.project),
        pl.lit(C.COMPONENT).alias(ClaimExtraItem.component),
        # 추가
        pl.col("invoice_id").alias(ClaimExtraItem.source_invoice_id),
        pl.col("source_file_name").alias(ClaimExtraItem.source_file_name),
    )

    output.write_table(result)
