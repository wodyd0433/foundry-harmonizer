"""VW FG Warranty Claim — VW Claims Initial → 표준 WarrantyClaim 스키마 변환.

엔진: Lightweight (Polars). 입력 348행 — Rule D-1 (Polars 우선).
"""
import polars as pl
from transforms.api import transform, Input, Output

from myproject.datasets.vw.vw_fg import _constants as C
from myproject.schemas.warranty_claim import WarrantyClaim


@transform.using(
    source=Input(C.VW_CLAIMS_INITIAL_RID),
    output=Output(C.OUTPUT_WARRANTY_CLAIM, checks=WarrantyClaim.checks("VW FG")),
)
def compute(source, output):
    df = source.polars(lazy=True)

    # 완전 중복 행 제거 (upstream 파싱 이슈로 일부 note에 exact duplicate 존재)
    df = df.unique()

    # null VIN 또는 repair_date 필터링 (PK 생성 불가) + Credit 인보이스 제외
    df = df.filter(
        pl.col("vin").is_not_null()
        & (pl.col("vin") != "")
        & pl.col("repair_date").is_not_null()
        & (pl.col("invoice_type") == C.DEBIT_INVOICE_TYPE)
    )

    # customer_id 사전 계산 (PK 함수가 pl.col("customer_id") 를 참조)
    df = df.with_columns(C.customer_id_expr().alias("customer_id"))

    # PK 생성
    result = df.with_columns(
        C.claim_pk_expr().alias(WarrantyClaim.claim_pk),
        C.repair_event_pk_expr().alias(WarrantyClaim.repair_event_pk),
    )

    # 표준 WarrantyClaim 스키마 매핑
    result = result.select(
        # PK
        pl.col(WarrantyClaim.claim_pk),
        pl.col(WarrantyClaim.repair_event_pk),
        # 식별 정보
        pl.col("claim_identification_key").alias(WarrantyClaim.claim_id),
        pl.col("vin").alias(WarrantyClaim.vin),
        # customer_id: oem 기반 동적 매핑 (C.customer_id_expr() 로 사전 계산됨)
        pl.col("customer_id").alias(WarrantyClaim.customer_id),
        pl.lit(C.CLAIM_CATEGORY).alias(WarrantyClaim.claim_category),
        # 날짜/마일리지
        pl.col("repair_date").alias(WarrantyClaim.repair_date),
        pl.lit(None, dtype=pl.Date).alias(WarrantyClaim.occurrence_date),
        pl.lit(None, dtype=pl.Date).alias(WarrantyClaim.received_date),
        pl.col("mileage").cast(pl.Int64).alias(WarrantyClaim.mileage),
        pl.lit(C.DEFAULT_MILEAGE_TYPE).alias(WarrantyClaim.mileage_type),
        # 위치 정보
        pl.col("country_name").alias(WarrantyClaim.country_name),
        pl.col("country_ISO_alpha2").alias(WarrantyClaim.country_ISO_alpha2),
        pl.col("market").alias(WarrantyClaim.market),
        # 프로젝트
        pl.col("project").alias(WarrantyClaim.project),
        # 인보이스 정보
        pl.col("invoice_id").alias(WarrantyClaim.invoice_id),
        pl.col("invoice_date").alias(WarrantyClaim.invoice_date),
        # 비용 — TF=100 raw (표준 스키마의 *_cost)
        pl.col("material_cost_before_tf").alias(WarrantyClaim.part_cost),
        pl.col("labour_cost_before_tf").alias(WarrantyClaim.labor_cost),
        pl.col("additional_cost_before_tf").alias(WarrantyClaim.extra_cost),
        pl.col("total_cost_before_tf").alias(WarrantyClaim.total_cost),
        # 비용 — post-TF (표준 스키마의 *_cost_tf)
        pl.col("material_cost_tf").alias(WarrantyClaim.part_cost_tf),
        pl.col("labour_cost_tf").alias(WarrantyClaim.labor_cost_tf),
        pl.col("additional_cost_tf").alias(WarrantyClaim.extra_cost_tf),
        pl.col("total_cost_tf").alias(WarrantyClaim.total_cost_tf),
        # 비용 — USD (TF=100 기준)
        pl.col("material_cost_before_tf_usd").alias(WarrantyClaim.part_cost_usd),
        pl.col("labour_cost_before_tf_usd").alias(WarrantyClaim.labor_cost_usd),
        pl.col("additional_cost_before_tf_usd").alias(WarrantyClaim.extra_cost_usd),
        pl.col("total_cost_before_tf_usd").alias(WarrantyClaim.total_cost_usd),
        # 비용 — USD post-TF
        pl.col("material_cost_tf_usd").alias(WarrantyClaim.part_cost_usd_tf),
        pl.col("labour_cost_tf_usd").alias(WarrantyClaim.labor_cost_usd_tf),
        pl.col("additional_cost_tf_usd").alias(WarrantyClaim.extra_cost_usd_tf),
        pl.col("charged_amount_tf_usd").alias(WarrantyClaim.total_cost_usd_tf),
        # 통화/환율
        pl.col("currency").alias(WarrantyClaim.currency_code),
        pl.col("exchange_rate").alias(WarrantyClaim.exchange_rate_to_usd),
        # 기타 (표준 스키마에 존재하지만 VW FG 에서 null 인 컬럼)
        pl.lit(None, dtype=pl.List(pl.Utf8)).alias(WarrantyClaim.serial_number),
        pl.lit(None, dtype=pl.List(pl.Utf8)).alias(WarrantyClaim.dtc),
        pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.voc),
        pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.city),
        pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.state),
        pl.col("source_file_name").alias(WarrantyClaim.invoice_filename),
    )

    output.write_table(result)
