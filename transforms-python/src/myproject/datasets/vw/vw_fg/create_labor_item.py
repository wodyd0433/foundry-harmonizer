"""VW FG Claim Labor Item — VW Claims Initial → 표준 ClaimLaborItem 스키마.

VW FG 는 claim 당 1개의 labor item. 1:1 매핑.
labour_operation 컬럼이 전체 null → LABOR_CODE 상수 사용.
엔진: Lightweight (Polars). Rule D-1.
"""
import polars as pl
from transforms.api import transform, Input, Output

from myproject.datasets.vw.vw_fg import _constants as C
from myproject.schemas.claim_labor_item import ClaimLaborItem


@transform.using(
    source=Input("ri.foundry.main.dataset.fb1b45e7-34ef-46ea-929b-1cae7f35d63d"),
    output=Output("ri.foundry.main.dataset.1f4c64aa-d876-4973-a810-d98a96518345", checks=ClaimLaborItem.checks("VW FG")),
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

    # labour_cost 가 null 이 아닌 행만
    df = df.filter(pl.col("labour_cost_before_tf").is_not_null())

    # customer_id 사전 계산 (PK 함수가 pl.col("customer_id") 를 참조)
    df = df.with_columns(C.customer_id_expr().alias("customer_id"))

    result = df.select(
        C.line_item_pk_expr("LABOR").alias(ClaimLaborItem.claim_labor_item_pk),
        C.claim_pk_expr().alias(ClaimLaborItem.claim_pk),
        pl.col("vin").alias(ClaimLaborItem.vin),
        pl.col("customer_id").alias(ClaimLaborItem.customer_id),
        # Labor 식별 — labour_operation 전체 null → 상수값 사용
        pl.lit(C.LABOR_CODE).alias(ClaimLaborItem.labor_code),
        pl.lit(None, dtype=pl.Utf8).alias(ClaimLaborItem.labor_description),
        pl.col("time_units").alias(ClaimLaborItem.labor_hours),
        # 비용
        pl.col("labour_cost_before_tf").alias(ClaimLaborItem.labor_cost),
        pl.col("labour_rate").alias(ClaimLaborItem.cost_per_hour),
        pl.col("currency").alias(ClaimLaborItem.currency_code),
        pl.col("exchange_rate").alias(ClaimLaborItem.exchange_rate_to_usd),
        pl.col("labour_cost_before_tf_usd").alias(ClaimLaborItem.labor_cost_usd),
        # TF 적용
        pl.col("technical_factor").alias(ClaimLaborItem.technical_factor),
        pl.col("labour_cost_tf").alias(ClaimLaborItem.labor_cost_tf),
        pl.col("labour_cost_tf_usd").alias(ClaimLaborItem.labor_cost_usd_tf),
        # 날짜/프로젝트
        pl.col("invoice_date").alias(ClaimLaborItem.paid_date),
        pl.col("project").alias(ClaimLaborItem.project),
        pl.lit(C.COMPONENT).alias(ClaimLaborItem.component),
        # 추가
        pl.col("invoice_id").alias(ClaimLaborItem.source_invoice_id),
        pl.col("source_file_name").alias(ClaimLaborItem.source_file_name),
    )

    output.write_table(result)
