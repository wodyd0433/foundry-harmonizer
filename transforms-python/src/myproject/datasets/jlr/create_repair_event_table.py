"""JLR Repair Event — Merge Quarterly + Sample Market repair events.

v2 변경사항 (2026-06-15): claim_category 분리 (GM 구조와 동일)
  - QTR/Pack: group_by(["Claim_ID", "claim_category"]) → category별 비용 분리
  - repair_event_pk: JLR-VIN-DATE → JLR-VIN-DATE-{category}
  - pl.lit("General") 하드코딩 제거 → 실제 claim_category 사용
  - IQR 통계(outlier 룰)가 category별로 분리되어 H441 고액 수리가 General 통계 오염 방지
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.customer import Customer
from ...schemas.repair_event import RepairEvent
from ..shared import MILEAGE_TYPE_MAP


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.b797cee7-b578-48cd-b947-dd758025e0e1",
        checks=RepairEvent.checks(),
    ),
    qtr_enriched=Input(
        "ri.foundry.main.dataset.01a8ad36-b5e5-4722-a80e-79f5757efd96"
    ),  # quarterly_enriched
    sm_enriched=Input(
        "ri.foundry.main.dataset.d9721cdb-6a31-424b-9eb7-f691f7b5464c"
    ),  # samplemarket_enriched
    pack_enriched=Input(
        "ri.foundry.main.dataset.8a97528e-967b-4731-ae91-3b47c91fe8d7"
    ),  # pack_enriched
    exchange_rate=Input("ri.foundry.main.dataset.c62eac99-b031-47ec-b709-abd6fa27b66f"),  # 일별 환율 테이블 (GBP_USD)
)
def compute(
    output_dataset: LightweightOutput,
    qtr_enriched: LightweightInput,
    sm_enriched: LightweightInput,
    pack_enriched: LightweightInput,
    exchange_rate: LightweightInput,
):
    # ── 환율 테이블 준비 (GBP → USD) ──────────────────────────────────────
    fx_df = (
        exchange_rate.polars()
        .select([pl.col("date").alias("_fx_date"), pl.col("GBP_USD").alias("_fx_rate")])
        .filter(pl.col("_fx_rate").is_not_null())
        .sort("_fx_date")
    )

    qtr_df = qtr_enriched.polars()
    sm_df = sm_enriched.polars()

    # -----------------------------------------------------------
    # 1. Quarterly claims — v1.0: 클레임별 사전 집계 후 정규화
    #    이유: QTR enriched가 전체 부품 행 포함(필터 제거)으로 변경되어
    #    Claim_ID당 여러 행이 존재. Labor_Cost/Total은 클레임 공통값이므로
    #    먼저 Claim_ID로 group_by하여 1행으로 줄인 후 Repair Event 집계에 사용.
    # -----------------------------------------------------------
    # Extra cost columns from quarterly_enriched (per-part allocations — must sum)
    _EXTRA_COLS = ["Logistic", "Landing", "Handling", "Sundry", "Market_Specific_VAT", "Associate", "Mark_up"]
    _extra_sum = sum(pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0) for c in _EXTRA_COLS)

    # v2: claim_category 추가 (quarterly_enriched에 이미 존재)
    qtr_df = qtr_df.with_columns(
        pl.col("claim_category").fill_null("General"),  # null safety
    )

    qtr_claims = (
        qtr_df.group_by(["Claim_ID", "claim_category"])  # v2: category별 분리
        .agg(
            pl.first("VIN"),
            pl.first("repair_date"),
            pl.first("mileage"),
            pl.first("mileage_type"),
            pl.col("Labor_Cost")
            .cast(pl.Float64, strict=False)
            .fill_null(0.0)
            .sum(),  # Labour은 1개 행에만 존재 → sum = 해당 행 값
            pl.col("Part_Cost").cast(pl.Float64, strict=False).fill_null(0.0).sum(),  # 부품별 합산
            pl.col("Total").cast(pl.Float64, strict=False).fill_null(0.0).sum(),  # 행별 소계 합산 = 클레임 전체 합계
            (_extra_sum).sum().alias("extra_cost_raw"),  # Extra cost 항목 합산
            pl.first("technical_factor"),
            pl.first("vehicle_name"),
            pl.first("invoice_date"),
            # total_cost_tf: 행별 TF를 먼저 곱한 후 합산 → SUM(Total_i × TF_i)
            # first(TF)를 전체 합산에 곱하면 행마다 TF가 다를 경우 오차 발생
            (pl.col("Total").cast(pl.Float64, strict=False).fill_null(0.0) * (pl.col("technical_factor") / 100.0)).sum().alias("total_cost_tf"),
        )
        .select(
            pl.col("VIN").alias("vin"),
            pl.col("repair_date").str.to_date("%Y-%m-%d", strict=False).alias("repair_date"),
            pl.col("mileage").cast(pl.Float64, strict=False).cast(pl.Int64, strict=False).alias("mileage"),
            pl.col("mileage_type"),
            pl.col("Labor_Cost").cast(pl.Float64, strict=False).alias("labor_cost"),
            pl.col("Part_Cost").cast(pl.Float64, strict=False).alias("part_cost"),
            pl.col("extra_cost_raw").alias("extra_cost"),
            pl.col("Total").cast(pl.Float64, strict=False).alias("total_cost"),
            pl.col("claim_category"),  # v2: 실제 category 유지
            pl.lit(Customer.JLR).alias("customer_id"),
            pl.lit(None).cast(pl.Date).alias("received_date"),
            # QTR: vehicle_name → project 추출. null/빈 VIN으로 VFDB 조회 실패 시 X590 폴백.
            # SM과 동일 패턴 (단일 프로젝트 JLR X590, 2026-06-24)
            pl.coalesce([
                pl.col("vehicle_name").str.extract(r"\(([^)]+)\)", 1),
                pl.lit("X590"),
            ]).alias("project"),
            pl.col("invoice_date").str.to_date("%Y-%m-%d", strict=False).alias("invoice_date"),
            (pl.col("Labor_Cost").cast(pl.Float64, strict=False) * (pl.col("technical_factor") / 100.0)).alias(
                "labor_cost_tf"
            ),
            (pl.col("Part_Cost").cast(pl.Float64, strict=False) * (pl.col("technical_factor") / 100.0)).alias(
                "part_cost_tf"
            ),
            (pl.col("extra_cost_raw") * (pl.col("technical_factor") / 100.0)).alias("extra_cost_tf"),
            pl.col("total_cost_tf"),  # .agg()에서 SUM(Total_i × TF_i)로 계산된 값 사용
        )
    )

    # -----------------------------------------------------------
    # 2. Pack claims — same extra cols as QTR
    # -----------------------------------------------------------
    pack_df = pack_enriched.polars()
    _EXTRA_COLS_PACK = _EXTRA_COLS  # Pack uses same extra columns as QTR
    _pack_extra_sum = sum(pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0) for c in _EXTRA_COLS_PACK)

    if not pack_df.is_empty():
        pack_df = pack_df.with_columns(
            pl.col("claim_category").fill_null("General"),
        )
        pack_claims = (
            pack_df.group_by(["Claim_ID", "claim_category"])  # v2: category별 분리
            .agg(
                pl.first("VIN"),
                pl.first("repair_date"),
                pl.first("mileage"),
                pl.first("mileage_type"),
                pl.col("Labor_Cost").cast(pl.Float64, strict=False).fill_null(0.0).sum(),
                pl.col("Part_Cost").cast(pl.Float64, strict=False).fill_null(0.0).sum(),
                pl.col("Total").cast(pl.Float64, strict=False).fill_null(0.0).sum(),
                (_pack_extra_sum).sum().alias("extra_cost_raw"),
                pl.first("technical_factor"),
                pl.first("vehicle_name"),
                pl.first("invoice_date"),
                # Pack total_cost_tf: TF 미적용 (원금 그대로).
                # 이유: ClaimGuard Amount에 원청구 금액(Total Agreed) 표시 목적.
                # 50/50 클레임(TF=50%)에 TF를 적용하면 원금 대비 절반만 표시됨.
                # contestable 계산은 compute_contestable_cost.py의 total_cost(RAW) cap 사용 → 영향 없음.
                pl.col("Total").cast(pl.Float64, strict=False).fill_null(0.0).sum().alias("total_cost_tf"),
            )
            .select(
                pl.col("VIN").alias("vin"),
                pl.col("repair_date").str.to_date("%Y-%m-%d", strict=False).alias("repair_date"),
                pl.col("mileage").cast(pl.Float64, strict=False).cast(pl.Int64, strict=False).alias("mileage"),
                pl.col("mileage_type"),
                pl.col("Labor_Cost").cast(pl.Float64, strict=False).alias("labor_cost"),
                pl.col("Part_Cost").cast(pl.Float64, strict=False).alias("part_cost"),
                pl.col("extra_cost_raw").alias("extra_cost"),
                pl.col("Total").cast(pl.Float64, strict=False).alias("total_cost"),
                pl.col("claim_category"),  # v2: Pack도 실제 category 유지
                pl.lit(Customer.JLR).alias("customer_id"),
                pl.lit(None).cast(pl.Date).alias("received_date"),
                # Pack: vehicle_name → project 추출. X590 폴백 (SM과 동일 패턴, 2026-06-24)
                pl.coalesce([
                    pl.col("vehicle_name").str.extract(r"\(([^)]+)\)", 1),
                    pl.lit("X590"),
                ]).alias("project"),
                pl.col("invoice_date").str.to_date("%Y-%m-%d", strict=False).alias("invoice_date"),
                (pl.col("Labor_Cost").cast(pl.Float64, strict=False) * (pl.col("technical_factor") / 100.0)).alias("labor_cost_tf"),
                (pl.col("Part_Cost").cast(pl.Float64, strict=False) * (pl.col("technical_factor") / 100.0)).alias("part_cost_tf"),
                (pl.col("extra_cost_raw") * (pl.col("technical_factor") / 100.0)).alias("extra_cost_tf"),
                pl.col("total_cost_tf"),
            )
        )

    # -----------------------------------------------------------
    # 3. Sample Market claims — normalise columns (SM 없으면 스킵)
    # -----------------------------------------------------------
    if sm_df.is_empty():
        claims_base = qtr_claims
    else:
        _sm_extra = pl.col("Handling").cast(pl.Float64, strict=False).fill_null(0.0) + pl.col("Miscellaneous").cast(
            pl.Float64, strict=False
        ).fill_null(0.0)
        sm_claims = sm_df.select(
            pl.col("VIN").alias("vin"),
            pl.col("repair_date").str.to_date("%Y-%m-%d", strict=False).alias("repair_date"),
            pl.col("mileage").cast(pl.Float64, strict=False).cast(pl.Int64, strict=False).alias("mileage"),
            pl.col("mileage_type").alias("mileage_type"),
            pl.col("Labor_Cost").cast(pl.Float64, strict=False).alias("labor_cost"),
            pl.col("Part_Cost").cast(pl.Float64, strict=False).alias("part_cost"),
            _sm_extra.alias("extra_cost"),
            # total_cost: Total 컬럼이 null인 경우(SM H441 등) 개별 비용 컴포넌트 합산으로 폴백
            # 이유: SM 인보이스 파일에 Total 컬럼이 없거나 null → RE.total_cost=0 → ClaimGuard Amount=£0
            pl.coalesce([
                pl.col("Total").cast(pl.Float64, strict=False),
                pl.col("Labor_Cost").cast(pl.Float64, strict=False).fill_null(0.0)
                + pl.col("Part_Cost").cast(pl.Float64, strict=False).fill_null(0.0)
                + _sm_extra,
            ]).alias("total_cost"),
            # v2 (2026-06-18): SM도 실제 claim_category 사용 (H441→Action, Non-H441→General)
            # 이전: pl.lit("General") 하드코딩 → SM H441 Action의 repair_event_pk가
            # JLR-VIN-DATE-General로 생성되어 Warranty Claim(Action)과 join 실패 → repair_event_pk=null
            pl.col("claim_category").fill_null("General").alias("claim_category"),
            pl.lit(Customer.JLR).alias("customer_id"),
            pl.lit(None).cast(pl.Date).alias("received_date"),
            # SM 미등록 VIN: vehicle_name=null → project=null → ClaimGuard X590 필터 누락
            # → X590 폴백 (모든 JLR SM 클레임은 X590 프로젝트)
            pl.coalesce([
                pl.col("vehicle_name").str.extract(r"\(([^)]+)\)", 1),
                pl.lit("X590"),
            ]).alias("project"),
            # SM invoice_date: issue_table JOIN 실패(Claim_ID=null)로 null → inv_invoice_id 파싱
            # 예: MRMASM251203 → 마지막 6자리 "251203" → 2025-12-03
            pl.coalesce([
                pl.col("invoice_date").str.to_date("%Y-%m-%d", strict=False),
                pl.col("inv_invoice_id").str.slice(-6).str.to_date("%y%m%d", strict=False),
            ]).alias("invoice_date"),
            (pl.col("Labor_Cost").cast(pl.Float64, strict=False) * (pl.col("technical_factor") / 100.0)).alias(
                "labor_cost_tf"
            ),
            (pl.col("Part_Cost").cast(pl.Float64, strict=False) * (pl.col("technical_factor") / 100.0)).alias(
                "part_cost_tf"
            ),
            (_sm_extra * (pl.col("technical_factor") / 100.0)).alias("extra_cost_tf"),
            # total_cost_tf: total_cost(컴포넌트 폴백 적용) × TF
            (pl.coalesce([
                pl.col("Total").cast(pl.Float64, strict=False),
                pl.col("Labor_Cost").cast(pl.Float64, strict=False).fill_null(0.0)
                + pl.col("Part_Cost").cast(pl.Float64, strict=False).fill_null(0.0)
                + _sm_extra,
            ]) * (pl.col("technical_factor") / 100.0)).alias("total_cost_tf"),
        )
        claims_base = pl.concat([qtr_claims, sm_claims])

    # Add Pack claims if available
    if not pack_df.is_empty():
        claims_base = pl.concat([claims_base, pack_claims])

    # -----------------------------------------------------------
    # 3. filter nulls, build PK, then aggregate
    # -----------------------------------------------------------
    # v2: repair_event_pk에 claim_category 포함 → GM과 동일 구조
    all_claims = claims_base.filter(pl.col("vin").is_not_null() & pl.col("repair_date").is_not_null()).with_columns(
        pl.concat_str(
            [pl.col("customer_id"), pl.col("vin"), pl.col("repair_date").cast(pl.Utf8), pl.col("claim_category")],
            separator="-",
        ).alias("repair_event_pk"),
    )

    repair_events = all_claims.group_by("repair_event_pk").agg(
        pl.col("vin").first(),
        pl.col("customer_id").first(),
        pl.col("claim_category").first(),
        pl.col("repair_date").max(),
        pl.col("received_date").first(),
        pl.col("mileage").min(),
        pl.col("mileage_type").first(),
        pl.len().cast(pl.Int64).alias("claim_count"),
        pl.col("labor_cost").sum(),
        pl.col("part_cost").sum(),
        pl.col("extra_cost").sum(),
        pl.col("total_cost").sum(),
        pl.col("labor_cost_tf").sum(),
        pl.col("part_cost_tf").sum(),
        pl.col("extra_cost_tf").sum(),
        pl.col("total_cost_tf").sum(),
        pl.col("project").first(),
        pl.col("invoice_date").max().alias("latest_invoice_date"),
    )

    # -----------------------------------------------------------
    # 4. Final select — column order matches RepairEvent.SCHEMA
    # -----------------------------------------------------------
    result = repair_events.select(
        pl.col("repair_event_pk").alias(RepairEvent.repair_event_pk),
        pl.col("vin").alias(RepairEvent.vin),
        pl.col("customer_id").alias(RepairEvent.customer_id),
        pl.col("claim_category").alias(RepairEvent.claim_category),  # v2: 하드코딩 제거
        pl.col("project").alias(RepairEvent.project),
        (pl.col("customer_id") + pl.lit("-") + pl.col("project")).alias(RepairEvent.project_pk),
        pl.col("received_date").alias(RepairEvent.received_date),
        pl.col("repair_date").alias(RepairEvent.repair_date),
        pl.col("mileage").alias(RepairEvent.mileage),
        pl.col("mileage_type").alias(RepairEvent.mileage_type),
        pl.col("claim_count").alias(RepairEvent.claim_count),
        pl.col("labor_cost").alias(RepairEvent.labor_cost),
        pl.col("part_cost").alias(RepairEvent.part_cost),
        pl.col("extra_cost").alias(RepairEvent.extra_cost),
        pl.col("total_cost").alias(RepairEvent.total_cost),
        pl.lit("GBP").cast(pl.Utf8).alias(RepairEvent.currency_code),
        pl.lit(1.30).cast(pl.Float64).alias(RepairEvent.exchange_rate_to_usd),
        (pl.col("labor_cost") * 1.30).alias(RepairEvent.labor_cost_usd),
        (pl.col("part_cost") * 1.30).alias(RepairEvent.part_cost_usd),
        (pl.col("extra_cost") * 1.30).alias(RepairEvent.extra_cost_usd),
        (pl.col("total_cost") * 1.30).alias(RepairEvent.total_cost_usd),
        pl.col("labor_cost_tf").alias(RepairEvent.labor_cost_tf),
        pl.col("part_cost_tf").alias(RepairEvent.part_cost_tf),
        pl.col("extra_cost_tf").alias(RepairEvent.extra_cost_tf),
        pl.col("total_cost_tf").alias(RepairEvent.total_cost_tf),
        (pl.col("labor_cost_tf") * 1.30).alias(RepairEvent.labor_cost_usd_tf),
        (pl.col("part_cost_tf") * 1.30).alias(RepairEvent.part_cost_usd_tf),
        (pl.col("extra_cost_tf") * 1.30).alias(RepairEvent.extra_cost_usd_tf),
        (pl.col("total_cost_tf") * 1.30).alias(RepairEvent.total_cost_usd_tf),
        pl.col("latest_invoice_date").alias(RepairEvent.latest_invoice_date),
        (pl.col("vin") + pl.lit(" (") + pl.col("repair_date").cast(pl.Utf8) + pl.lit(")")).alias(RepairEvent.title),
    )

    result = result.with_columns(pl.col(RepairEvent.mileage_type).replace(MILEAGE_TYPE_MAP))

    # ── 환율 적용: latest_invoice_date 기준 GBP_USD asof join → USD 컬럼 재계산 ──
    result = (
        result
        .sort(RepairEvent.latest_invoice_date, nulls_last=True)
        .join_asof(fx_df, left_on=RepairEvent.latest_invoice_date, right_on="_fx_date", strategy="backward")
        .with_columns([
            pl.col("_fx_rate").fill_null(1.30).alias(RepairEvent.exchange_rate_to_usd),
            (pl.col(RepairEvent.labor_cost) * pl.col("_fx_rate").fill_null(1.30)).alias(RepairEvent.labor_cost_usd),
            (pl.col(RepairEvent.part_cost) * pl.col("_fx_rate").fill_null(1.30)).alias(RepairEvent.part_cost_usd),
            (pl.col(RepairEvent.extra_cost) * pl.col("_fx_rate").fill_null(1.30)).alias(RepairEvent.extra_cost_usd),
            (pl.col(RepairEvent.total_cost) * pl.col("_fx_rate").fill_null(1.30)).alias(RepairEvent.total_cost_usd),
            (pl.col(RepairEvent.labor_cost_tf) * pl.col("_fx_rate").fill_null(1.30)).alias(RepairEvent.labor_cost_usd_tf),
            (pl.col(RepairEvent.part_cost_tf) * pl.col("_fx_rate").fill_null(1.30)).alias(RepairEvent.part_cost_usd_tf),
            (pl.col(RepairEvent.extra_cost_tf) * pl.col("_fx_rate").fill_null(1.30)).alias(RepairEvent.extra_cost_usd_tf),
            (pl.col(RepairEvent.total_cost_tf) * pl.col("_fx_rate").fill_null(1.30)).alias(RepairEvent.total_cost_usd_tf),
        ])
        .drop(["_fx_rate", "_fx_date"])
    )

    output_dataset.write_table(result)
