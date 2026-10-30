"""VW FG Warranty Claim — VW Claims Initial → 표준 WarrantyClaim 스키마 변환.

Common_Freightcost 합성 클레임 포함 (AUDI FG 방식과 동일):
- freight_cost_invoice > 0 인 인보이스별 1개 합성 클레임 생성
- vin = null, project = "Common_Freightcost", extra_cost = freight_cost_invoice

엔진: Lightweight (Polars). 입력 348행 + ~30 freight 합성행 — Rule D-1 (Polars 우선).
"""
import polars as pl
from transforms.api import transform, Input, Output

from myproject.datasets.shared import repair_shop_id_expr, repair_shop_pk_expr
from myproject.datasets.vw.vw_fg import _constants as C
from myproject.schemas.warranty_claim import WarrantyClaim

# 운송비(freight) 합성 claim 은 TF=100 (before_tf = tf) → claim TF 1.0
FREIGHT_TECHNICAL_FACTOR = 1.0


@transform.using(
    source=Input("ri.foundry.main.dataset.fb1b45e7-34ef-46ea-929b-1cae7f35d63d"),
    output=Output("ri.foundry.main.dataset.47a97a8c-b772-4b22-ab84-3bde575e3b80", checks=WarrantyClaim.checks("VW FG")),
)
def compute(source, output):
    df = source.polars(lazy=True)

    # 완전 중복 행 제거 (upstream 파싱 이슈로 일부 note에 exact duplicate 존재)
    df = df.unique()

    # customer_id 사전 계산 (PK 함수가 pl.col("customer_id") 를 참조)
    df = df.with_columns(C.customer_id_expr().alias("customer_id"))

    # ── Base Claims: null VIN/repair_date 제외 + Credit 인보이스 제외 ────────
    base_df = df.filter(
        pl.col("vin").is_not_null()
        & (pl.col("vin") != "")
        & pl.col("repair_date").is_not_null()
        & (pl.col("invoice_type") == C.DEBIT_INVOICE_TYPE)
    )

    # PK 생성
    base_result = base_df.with_columns(
        C.claim_pk_expr().alias(WarrantyClaim.claim_pk),
        C.repair_event_pk_expr().alias(WarrantyClaim.repair_event_pk),
        # 정비소 코드(Händlernummer). customer_id 가 브랜드별이라 FK 도 브랜드별로 갈린다.
        repair_shop_id_expr("dealer_number").alias(WarrantyClaim.repair_shop_id),
    )

    # 표준 WarrantyClaim 스키마 매핑
    base_claims = base_result.select(
        # PK
        pl.col(WarrantyClaim.claim_pk),
        pl.col(WarrantyClaim.repair_event_pk),
        # 식별 정보
        pl.col("claim_identification_key").alias(WarrantyClaim.claim_id),
        pl.col("vin").alias(WarrantyClaim.vin),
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
        # claim 단위 TF = 원천 technical_factor (0~1)
        pl.col("technical_factor").cast(pl.Float64, strict=False).alias(WarrantyClaim.technical_factor),
        # 통화/환율
        pl.col("currency").alias(WarrantyClaim.currency_code),
        pl.col("exchange_rate").alias(WarrantyClaim.exchange_rate_to_usd),
        # 기타 (표준 스키마에 존재하지만 VW FG 에서 null 인 컬럼)
        pl.lit(None, dtype=pl.List(pl.Utf8)).alias(WarrantyClaim.serial_number),
        pl.lit(None, dtype=pl.List(pl.Utf8)).alias(WarrantyClaim.dtc),
        pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.voc),
        pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.city),
        pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.state),
        pl.col(WarrantyClaim.repair_shop_id),
        repair_shop_pk_expr(pl.col("customer_id")).alias(WarrantyClaim.repair_shop_pk),
        pl.col("source_file_name").alias(WarrantyClaim.invoice_filename),
    )

    # ── Freight Claims: 인보이스별 Common_Freightcost 합성 클레임 ────────────
    # Debit 인보이스 중 freight_cost_invoice > 0 인 행만 대상
    freight_source = df.filter(
        (pl.col("invoice_type") == C.DEBIT_INVOICE_TYPE)
        & pl.col("freight_cost_invoice").is_not_null()
        & (pl.col("freight_cost_invoice") > 0)
        & pl.col("invoice_date").is_not_null()
    )

    # 인보이스별 freight 집계: (customer_id, note_number, invoice_date) 단위
    freight_agg = freight_source.group_by(
        "customer_id", "note_number", "invoice_date"
    ).agg(
        pl.col("freight_cost_invoice").first().alias("_freight_cost"),
        pl.col("currency").first().alias("_currency"),
        pl.col("exchange_rate").first().alias("_exchange_rate"),
        pl.col("source_file_name").first().alias("_source_file_name"),
    )

    # freight 합성 클레임 PK 생성 + WarrantyClaim 스키마 매핑
    freight_claims = freight_agg.with_columns(
        C.freight_claim_pk_expr().alias(WarrantyClaim.claim_pk),
        C.freight_repair_event_pk_expr().alias(WarrantyClaim.repair_event_pk),
    ).select(
        pl.col(WarrantyClaim.claim_pk),
        pl.col(WarrantyClaim.repair_event_pk),
        # claim_id: FREIGHT-{note_number}
        (pl.lit("FREIGHT-") + pl.col("note_number")).alias(WarrantyClaim.claim_id),
        # vin = null (AUDI FG 와 동일: freight 는 특정 차량과 무관)
        pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.vin),
        pl.col("customer_id").alias(WarrantyClaim.customer_id),
        pl.lit(C.CLAIM_CATEGORY).alias(WarrantyClaim.claim_category),
        # 날짜/마일리지: freight 는 수리 이벤트가 아님
        pl.lit(None, dtype=pl.Date).alias(WarrantyClaim.repair_date),
        pl.lit(None, dtype=pl.Date).alias(WarrantyClaim.occurrence_date),
        pl.lit(None, dtype=pl.Date).alias(WarrantyClaim.received_date),
        pl.lit(None, dtype=pl.Int64).alias(WarrantyClaim.mileage),
        pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.mileage_type),
        # 위치 정보: null
        pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.country_name),
        pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.country_ISO_alpha2),
        pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.market),
        # 프로젝트
        pl.lit(C.FREIGHT_PROJECT).alias(WarrantyClaim.project),
        # 인보이스 정보
        pl.col("note_number").alias(WarrantyClaim.invoice_id),
        pl.col("invoice_date").alias(WarrantyClaim.invoice_date),
        # 비용: extra_cost = freight, 나머지 0 (TF=100 이므로 before_tf = tf)
        pl.lit(0.0).alias(WarrantyClaim.part_cost),
        pl.lit(0.0).alias(WarrantyClaim.labor_cost),
        pl.col("_freight_cost").alias(WarrantyClaim.extra_cost),
        pl.col("_freight_cost").alias(WarrantyClaim.total_cost),
        pl.lit(0.0).alias(WarrantyClaim.part_cost_tf),
        pl.lit(0.0).alias(WarrantyClaim.labor_cost_tf),
        pl.col("_freight_cost").alias(WarrantyClaim.extra_cost_tf),
        pl.col("_freight_cost").alias(WarrantyClaim.total_cost_tf),
        # USD: freight * exchange_rate
        pl.lit(0.0).alias(WarrantyClaim.part_cost_usd),
        pl.lit(0.0).alias(WarrantyClaim.labor_cost_usd),
        (pl.col("_freight_cost") * pl.col("_exchange_rate")).alias(WarrantyClaim.extra_cost_usd),
        (pl.col("_freight_cost") * pl.col("_exchange_rate")).alias(WarrantyClaim.total_cost_usd),
        pl.lit(0.0).alias(WarrantyClaim.part_cost_usd_tf),
        pl.lit(0.0).alias(WarrantyClaim.labor_cost_usd_tf),
        (pl.col("_freight_cost") * pl.col("_exchange_rate")).alias(WarrantyClaim.extra_cost_usd_tf),
        (pl.col("_freight_cost") * pl.col("_exchange_rate")).alias(WarrantyClaim.total_cost_usd_tf),
        pl.lit(FREIGHT_TECHNICAL_FACTOR, dtype=pl.Float64).alias(WarrantyClaim.technical_factor),
        # 통화/환율
        pl.col("_currency").alias(WarrantyClaim.currency_code),
        pl.col("_exchange_rate").alias(WarrantyClaim.exchange_rate_to_usd),
        # 기타
        pl.lit(None, dtype=pl.List(pl.Utf8)).alias(WarrantyClaim.serial_number),
        pl.lit(None, dtype=pl.List(pl.Utf8)).alias(WarrantyClaim.dtc),
        pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.voc),
        pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.city),
        pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.state),
        # freight 합성 클레임은 인보이스 단위라 정비소가 특정되지 않는다.
        pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.repair_shop_id),
        pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.repair_shop_pk),
        pl.col("_source_file_name").alias(WarrantyClaim.invoice_filename),
    )

    # ── 병합: base claims + freight claims ───────────────────────────────────
    result = pl.concat([base_claims, freight_claims], how="vertical_relaxed")

    # voc_code: VW FG 원천에 VOC 코드 없음 → null
    result = result.with_columns(pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.voc_code))

    output.write_table(result)
