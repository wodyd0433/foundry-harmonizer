"""VW FG Claim Part Item — VW Claims Initial → 표준 ClaimPartItem 스키마.

VW FG 는 claim 당 1개의 part item (module 단위 청구). 1:1 매핑.
엔진: Lightweight (Polars). Rule D-1.
"""
import polars as pl
from transforms.api import transform, Input, Output

from myproject.datasets.vw.vw_fg import _constants as C
from myproject.schemas.claim_part_item import ClaimPartItem


@transform.using(
    source=Input("ri.foundry.main.dataset.fb1b45e7-34ef-46ea-929b-1cae7f35d63d"),
    output=Output("ri.foundry.main.dataset.0e4147a9-60a6-40ef-926b-5dbd9cac9059", checks=ClaimPartItem.checks("VW FG")),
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

    # material_cost 가 null 이 아닌 행만 (part cost 가 있는 행)
    df = df.filter(pl.col("material_cost_before_tf").is_not_null())

    # customer_id 사전 계산 (PK 함수가 pl.col("customer_id") 를 참조)
    df = df.with_columns(C.customer_id_expr().alias("customer_id"))

    result = df.select(
        C.line_item_pk_expr("PART").alias(ClaimPartItem.claim_part_item_pk),
        C.claim_pk_expr().alias(ClaimPartItem.claim_pk),
        pl.col("vin").alias(ClaimPartItem.vin),
        pl.col("customer_id").alias(ClaimPartItem.customer_id),
        # Part 식별
        pl.col("mounted_part").alias(ClaimPartItem.part_number),
        pl.col("part_description").alias(ClaimPartItem.part_description),
        pl.col("part_quantity").alias(ClaimPartItem.quantity),
        # 비용
        pl.col("material_cost_before_tf").alias(ClaimPartItem.part_cost),
        pl.col("currency").alias(ClaimPartItem.currency_code),
        pl.col("exchange_rate").alias(ClaimPartItem.exchange_rate_to_usd),
        pl.col("material_cost_before_tf_usd").alias(ClaimPartItem.part_cost_usd),
        # TF 적용
        pl.col("technical_factor").alias(ClaimPartItem.technical_factor),
        pl.col("material_cost_tf").alias(ClaimPartItem.part_cost_tf),
        pl.col("material_cost_tf_usd").alias(ClaimPartItem.part_cost_usd_tf),
        # 날짜/프로젝트
        pl.col("invoice_date").alias(ClaimPartItem.paid_date),
        pl.col("project").alias(ClaimPartItem.project),
        pl.lit(C.COMPONENT).alias(ClaimPartItem.component),
        # 추가
        pl.col("invoice_id").alias(ClaimPartItem.source_invoice_id),
        pl.col("source_file_name").alias(ClaimPartItem.source_file_name),
    )

    output.write_table(result)
