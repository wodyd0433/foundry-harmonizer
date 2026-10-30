"""PSA Warranty Claim — from psa_expenses_unified (campaign + RMA).

Input: psa_expenses_unified (campaign + RMA 통합 데이터)
  - 컬럼명 모두 소문자 (combine_expenses에서 lower() 적용됨)
  - claim_id = tag_number(campaign) / claim_number(rma)
  - applicable_tf = "1.0"(campaign) / 가변값(rma)

PK design:
  - claim_pk        : PSA-{vin}-{claim_id}
  - repair_event_pk : PSA-{vin}-{repair_date}
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.warranty_claim import WarrantyClaim


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.f32582a0-5dbd-4ea4-b3c3-7ff9c1481726",
        checks=WarrantyClaim.checks(),
    ),
    psa_unified=Input("ri.foundry.main.dataset.c067f526-567a-4ef9-b8fd-b7cc9197213f"),
    exchange_rate=Input("ri.foundry.main.dataset.c62eac99-b031-47ec-b709-abd6fa27b66f"),
)
def compute(output_dataset: LightweightOutput, psa_unified: LightweightInput, exchange_rate: LightweightInput) -> None:
    df = psa_unified.polars()

    # ── 환율 테이블 준비 (EUR_USD, 날짜별) ───────────────────────────────────
    fx = (
        exchange_rate.polars()
        .select(
            pl.col("date").alias("_fx_date"),
            pl.col("EUR_USD").alias("_fx_rate"),
        )
        .sort("_fx_date")
        .drop_nulls(subset=["_fx_date", "_fx_rate"])
    )

    # ── Step 1: 타입 변환 ───────────────────────────────────────────────────
    df = df.with_columns(
        # Dates (이미 문자열)
        pl.col("repair_date").str.to_date("%Y-%m-%d", strict=False).alias("repair_date_parsed"),
        pl.col("accounting_date").str.to_date("%Y-%m-%d", strict=False).alias("accounting_date_parsed"),
        # Mileage
        pl.col("mileage").cast(pl.Float64, strict=False).round(0).cast(pl.Int64, strict=False).alias("mileage_parsed"),
        # Costs: original (딜러 원래 청구) 사용, null → 0.0
        pl.col("labor_cost").cast(pl.Float64, strict=False).fill_null(0.0).alias("labor_cost_f"),
        pl.col("part_cost").cast(pl.Float64, strict=False).fill_null(0.0).alias("part_cost_f"),
        pl.col("courtesy_cost").cast(pl.Float64, strict=False).fill_null(0.0).alias("courtesy_f"),
        pl.col("other_cost").cast(pl.Float64, strict=False).fill_null(0.0).alias("other_f"),
        pl.col("handling_cost").cast(pl.Float64, strict=False).fill_null(0.0).alias("handling_f"),
        pl.col("total_cost").cast(pl.Float64, strict=False).fill_null(0.0).alias("total_cost_f"),
        # TF: applicable_tf (String → Float64, default 1.0)
        pl.col("applicable_tf").cast(pl.Float64, strict=False).fill_null(1.0).alias("_tf"),
    )

    # ── Step 2: extra_cost 합산 ──────────────────────────────────────────────
    df = df.with_columns(
        (pl.col("courtesy_f") + pl.col("other_f") + pl.col("handling_f")).alias("extra_cost_f"),
    )

    # ── Step 3: TF 적용 (campaign=1.0, RMA=가변) ────────────────────────────
    df = df.with_columns(
        (pl.col("labor_cost_f") * pl.col("_tf")).alias("labor_cost_tf_f"),
        (pl.col("part_cost_f") * pl.col("_tf")).alias("part_cost_tf_f"),
        (pl.col("extra_cost_f") * pl.col("_tf")).alias("extra_cost_tf_f"),
        (pl.col("total_cost_f") * pl.col("_tf")).alias("total_cost_tf_f"),
    )

    # ── Step 4: 환율 join (accounting_date 기준 asof join) ───────────────────
    df = df.sort("accounting_date_parsed")
    df = df.join_asof(
        fx,
        left_on="accounting_date_parsed",
        right_on="_fx_date",
        strategy="backward",
    )

    # USD 변환 (날짜별 실제 환율 적용)
    df = df.with_columns(
        (pl.col("labor_cost_f") * pl.col("_fx_rate")).alias("labor_cost_usd_f"),
        (pl.col("part_cost_f") * pl.col("_fx_rate")).alias("part_cost_usd_f"),
        (pl.col("extra_cost_f") * pl.col("_fx_rate")).alias("extra_cost_usd_f"),
        (pl.col("total_cost_f") * pl.col("_fx_rate")).alias("total_cost_usd_f"),
        (pl.col("labor_cost_tf_f") * pl.col("_fx_rate")).alias("labor_cost_usd_tf_f"),
        (pl.col("part_cost_tf_f") * pl.col("_fx_rate")).alias("part_cost_usd_tf_f"),
        (pl.col("extra_cost_tf_f") * pl.col("_fx_rate")).alias("extra_cost_usd_tf_f"),
        (pl.col("total_cost_tf_f") * pl.col("_fx_rate")).alias("total_cost_usd_tf_f"),
    )

    # ── Step 5: PK 생성 ──────────────────────────────────────────────────────
    df = df.with_columns(
        # claim_pk: PSA-{vin}-{claim_id}-{claim_type}
        (pl.lit(Customer.PSA + "-") + pl.col("vin") + pl.lit("-") + pl.col("claim_id") + pl.lit("-") + pl.col("claim_type"))
        .alias(WarrantyClaim.claim_pk),
        # repair_event_pk: PSA-{vin}-{repair_date}
        pl.when(pl.col("repair_date_parsed").is_not_null())
        .then(
            pl.lit(Customer.PSA + "-") + pl.col("vin") + pl.lit("-") + pl.col("repair_date_parsed").cast(pl.Utf8)
        )
        .otherwise(None)
        .alias(WarrantyClaim.repair_event_pk),
    )

    # ── Step 6: 최종 select → WarrantyClaim 스키마 ───────────────────────────
    result = df.select(
        pl.col(WarrantyClaim.claim_pk),
        pl.col("claim_id").alias(WarrantyClaim.claim_id),
        pl.col("vin").alias(WarrantyClaim.vin),
        pl.lit(Customer.PSA).alias(WarrantyClaim.customer_id),
        pl.col("claim_type").alias(WarrantyClaim.claim_category),
        pl.col(WarrantyClaim.repair_event_pk),
        pl.col("mileage_parsed").alias(WarrantyClaim.mileage),
        pl.lit("kilometer").alias(WarrantyClaim.mileage_type),
        pl.col("repair_date_parsed").alias(WarrantyClaim.repair_date),
        pl.lit(None).cast(pl.Date).alias(WarrantyClaim.occurrence_date),
        pl.lit(None).cast(pl.Date).alias(WarrantyClaim.received_date),
        pl.col("country_name").alias(WarrantyClaim.country_name),
        pl.col("country_ISO_alpha2").alias(WarrantyClaim.country_ISO_alpha2),
        pl.col("country_ISO_alpha2").alias(WarrantyClaim.market),
        pl.col("invoice_id").alias(WarrantyClaim.invoice_id),
        pl.col("accounting_date_parsed").alias(WarrantyClaim.invoice_date),
        pl.col("project").alias(WarrantyClaim.project),
        pl.col("labor_cost_f").alias(WarrantyClaim.labor_cost),
        pl.col("part_cost_f").alias(WarrantyClaim.part_cost),
        pl.col("extra_cost_f").alias(WarrantyClaim.extra_cost),
        pl.col("total_cost_f").alias(WarrantyClaim.total_cost),
        pl.lit("EUR").alias(WarrantyClaim.currency_code),
        pl.col("_fx_rate").alias(WarrantyClaim.exchange_rate_to_usd),
        pl.col("labor_cost_usd_f").alias(WarrantyClaim.labor_cost_usd),
        pl.col("part_cost_usd_f").alias(WarrantyClaim.part_cost_usd),
        pl.col("extra_cost_usd_f").alias(WarrantyClaim.extra_cost_usd),
        pl.col("total_cost_usd_f").alias(WarrantyClaim.total_cost_usd),
        # claim 단위 TF = applicable_tf (campaign=1.0, RMA=가변)
        pl.col("_tf").alias(WarrantyClaim.technical_factor),
        pl.col("labor_cost_tf_f").alias(WarrantyClaim.labor_cost_tf),
        pl.col("part_cost_tf_f").alias(WarrantyClaim.part_cost_tf),
        pl.col("extra_cost_tf_f").alias(WarrantyClaim.extra_cost_tf),
        pl.col("total_cost_tf_f").alias(WarrantyClaim.total_cost_tf),
        pl.col("labor_cost_usd_tf_f").alias(WarrantyClaim.labor_cost_usd_tf),
        pl.col("part_cost_usd_tf_f").alias(WarrantyClaim.part_cost_usd_tf),
        pl.col("extra_cost_usd_tf_f").alias(WarrantyClaim.extra_cost_usd_tf),
        pl.col("total_cost_usd_tf_f").alias(WarrantyClaim.total_cost_usd_tf),
        pl.lit(None).cast(pl.List(pl.Utf8)).alias(WarrantyClaim.serial_number),
        pl.lit(None).cast(pl.List(pl.Utf8)).alias(WarrantyClaim.dtc),
        # voc_code: PSA Warranty Claim에는 VOC 정보 없음 → null (voc 매핑은 기존 유지)
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.voc_code),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.voc),
        pl.col("city").alias(WarrantyClaim.city),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.state),
        # 정비소: PSA 원천의 partner_id 는 distinct 7건짜리 파트너 계정이라 정비소
        # 식별자로 쓸 수 없고, city 도 445,876행 중 129행만 채워져 있다.
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.repair_shop_id),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.repair_shop_pk),
        pl.col("source_file").alias(WarrantyClaim.invoice_filename),

    )

    output_dataset.write_table(result)
