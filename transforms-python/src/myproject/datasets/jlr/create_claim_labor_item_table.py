"""JLR Claim Labor Item — Merge Quarterly + Sample Market labor cost items."""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.customer import Customer
from ...schemas.claim_labor_item import ClaimLaborItem

# Large Repair 분류 기준 Part Number 목록 (2025- 인보이스 기준)
# 해당 파트가 포함된 클레임은 'labor_module', 그 외는 'labor_part'
# 목적: Total Labor Cost Outlier 통계를 대형/소형 수리로 분리
_LARGE_PART_NUMBERS = [
    "T4K8155",   # BASE AND FRAME ASSEMBLY- HIGH VOLTAGE BATTERY
    "T4K14339",  # BASE PLATE ASSEMBLY - BATTERY ELECTRICAL MODULE
    "T4K14338",  # BATTERY ELECTRICAL MODULE ASSEMBLY
    "T4K14340",  # BATTERY ELECTRICAL MODULE
    "T4K8506",   # BATTERY ELECTRICAL MODULE (구형 PN)
    "431123460", # BATTERY MODULE - BATTERY ELECTRIC VEHICLE
]

# 2026+ 인보이스 확장 PN 목록 (extra item과 동일 기준 — 옵션 B 통일)
# T4K17608/T4K4888: NAS/유럽 신규 포맷에서 등장한 BATTERY MODULE PN
# Labor_Hour null이더라도 Labor_Cost 존재 → 실제 공임 발생 클레임으로 간주
_LARGE_PART_NUMBERS_2026 = _LARGE_PART_NUMBERS + [
    "T4K17608",  # BATTERY MODULE - BATTERY ELECTRIC VEHICLE (NAS 신규 PN)
    "T4K4888",   # BATTERY MODULE - BATTERY ELECTRIC VEHICLE (유럽 신규 PN)
]
_LARGE_PART_INVOICE_YEAR_THRESHOLD = "26"  # inv_invoice_id[7:9] >= "26" → 2026+

# 2026-10 fix: project 필드가 미등록 VIN(vehicle_name 미확인) 클레임에서 null로
# 떨어지던 버그 수정 — create_warranty_table.py는 이미
# coalesce([vehicle_name 추출, lit("X590")])로 fallback을 적용하는데, 이 파일은
# fallback 없이 추출값을 그대로 썼음. 그 결과 Claim Labor Item.project가 null인
# 클레임은 Claim Validation(customer_id, project) 구독 필터(INNER JOIN)에서
# 전부 조용히 탈락 — labor_time_mismatch_jlr 등 project를 참조하는 모든 검증 룰이
# 해당 클레임을 아예 분석하지 못함(실측: MRMASM260604 344건, MRMAQTR210331
# 1,036건 등 전체 1,568건 영향, 2026-10 JLR SM 2026 검증 세션에서 발견 — Labor
# Time Mismatch 집계가 CS 레퍼런스 대비 £170K 과소계상되던 근본 원인).
# Warranty Claim과 동일하게 X590 폴백 추가.
_JLR_PROJECT_FALLBACK = "X590"


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.008fdc8d-2863-4a08-9b29-9fa0ebf660b6",
        checks=ClaimLaborItem.checks(),
    ),
    qtr_enriched=Input("ri.foundry.main.dataset.01a8ad36-b5e5-4722-a80e-79f5757efd96"),  # quarterly_enriched,
    sm_enriched=Input("ri.foundry.main.dataset.d9721cdb-6a31-424b-9eb7-f691f7b5464c"),  # samplemarket_enriched,
    pack_enriched=Input("ri.foundry.main.dataset.8a97528e-967b-4731-ae91-3b47c91fe8d7"),  # pack_enriched
)
def compute(
    output_dataset: LightweightOutput,
    qtr_enriched: LightweightInput,
    sm_enriched: LightweightInput,
    pack_enriched: LightweightInput,
):
    # -----------------------------------------------------------
    # 1. Quarterly: Claim_ID-based labor items
    # LOP_Code / LOP_Description are not available in the JLR invoice.
    # labor_code: "labor_module" if claim contains a Large Repair part, else "labor_part"
    # -----------------------------------------------------------
    qtr_df = (
        qtr_enriched.polars(lazy=True)
        .with_columns(
            pl.col("Labor_Hour").cast(pl.Float64, strict=False),
            pl.col("Labor_Cost").cast(pl.Float64, strict=False),
        )
        .group_by(["Claim_ID", "claim_category"])  # Phase 4: Mixed Claim 분리
        .agg(
            pl.first("VIN"),
            pl.first("vehicle_name"),
            pl.first("Labor_Hour"),
            pl.first("Labor_Cost"),
            pl.first("technical_factor"),
            pl.first("Replacement_Type"),
            # 2026+: 확장 PN 목록 / 2025-: 기존 PN 목록 (extra item과 동일 기준)
            pl.when(
                pl.col("inv_invoice_id").is_not_null()
                & (pl.col("inv_invoice_id").str.slice(7, 2).fill_null("00") >= _LARGE_PART_INVOICE_YEAR_THRESHOLD)
            )
            .then(pl.col("Part_Code").is_in(_LARGE_PART_NUMBERS_2026))
            .otherwise(pl.col("Part_Code").is_in(_LARGE_PART_NUMBERS))
            .any()
            .alias("_claim_has_large"),
        )
        .with_columns(
            pl.when(
                pl.col("Labor_Hour").is_not_null() & pl.col("Labor_Cost").is_not_null() & (pl.col("Labor_Hour") != 0)
            )
            .then(pl.col("Labor_Cost") / pl.col("Labor_Hour"))
            .otherwise(None)
            .alias("cost_per_hour"),
            (pl.col("technical_factor") / 100.0).alias("_tf"),
        )
        .with_columns(
            pl.when(pl.col("_claim_has_large"))
            .then(pl.lit("labor_module"))
            .otherwise(pl.lit("labor_part"))
            .alias(ClaimLaborItem.labor_code),
        )
        .select(
            pl.concat_str(
                [pl.lit(Customer.JLR), pl.col("VIN"), pl.col("Claim_ID"), pl.col("claim_category"), pl.col(ClaimLaborItem.labor_code)],
                separator="-",
            ).alias(ClaimLaborItem.claim_labor_item_pk),  # Phase 4: category 추가
            pl.concat_str(
                [pl.lit(Customer.JLR), pl.col("VIN"), pl.col("Claim_ID"), pl.col("claim_category")],
                separator="-",
            ).alias(ClaimLaborItem.claim_pk),  # Phase 4: category suffix 추가
            pl.col("VIN").alias(ClaimLaborItem.vin),
            pl.lit(Customer.JLR).alias(ClaimLaborItem.customer_id),
            pl.col(ClaimLaborItem.labor_code),
            pl.lit(None).cast(pl.Utf8).alias(ClaimLaborItem.labor_description),
            pl.col("Labor_Hour").alias(ClaimLaborItem.labor_hours),
            pl.col("Labor_Cost").alias(ClaimLaborItem.labor_cost),
            pl.col("cost_per_hour").alias(ClaimLaborItem.cost_per_hour),
            pl.lit("GBP").cast(pl.Utf8).alias(ClaimLaborItem.currency_code),
            pl.lit(1.30).cast(pl.Float64).alias(ClaimLaborItem.exchange_rate_to_usd),
            (pl.col("Labor_Cost") * pl.lit(1.30)).alias(ClaimLaborItem.labor_cost_usd),
            pl.lit(None).cast(pl.Date).alias(ClaimLaborItem.paid_date),
            pl.col("_tf").alias(ClaimLaborItem.technical_factor),
            (pl.col("Labor_Cost") * pl.col("_tf")).alias(ClaimLaborItem.labor_cost_tf),
            (pl.col("Labor_Cost") * pl.lit(1.30) * pl.col("_tf")).alias(ClaimLaborItem.labor_cost_usd_tf),
            pl.coalesce([
                pl.col("vehicle_name").str.extract(r"\(([^)]+)\)", 1),
                pl.lit(_JLR_PROJECT_FALLBACK),
            ]).alias(ClaimLaborItem.project),
            pl.col("Replacement_Type").alias(ClaimLaborItem.component),
        )
    )

    # -----------------------------------------------------------
    # 2. Sample Market: Wr_Label-based labor items
    # SM Part_Code = 431123460 (BATTERY MODULE) → 항상 Large → labor_module
    # -----------------------------------------------------------
    sm_df = (
        sm_enriched.polars(lazy=True)
        .with_columns(
            pl.col("Labor_Hour").cast(pl.Float64, strict=False),
            pl.col("Labor_Cost").cast(pl.Float64, strict=False),
        )
        .with_columns(
            pl.when(
                pl.col("Labor_Hour").is_not_null() & pl.col("Labor_Cost").is_not_null() & (pl.col("Labor_Hour") != 0)
            )
            .then(pl.col("Labor_Cost") / pl.col("Labor_Hour"))
            .otherwise(None)
            .alias("cost_per_hour"),
            (pl.col("technical_factor") / 100.0).alias("_tf"),
            # SM은 항상 배터리 모듈 교체 → labor_module
            pl.when(pl.col("Part_Code").is_in(_LARGE_PART_NUMBERS))
            .then(pl.lit("labor_module"))
            .otherwise(pl.lit("labor_part"))
            .alias(ClaimLaborItem.labor_code),
        )
        .select(
            # 2026-09: Phase 4(claim_pk에 claim_category suffix 추가)가 Quarterly/Pack
            # 분기에만 적용되고 SM 분기는 누락되어 있었음 — Warranty Claim의 claim_pk
            # (JLR-VIN-Wr_Label-category)와 불일치해 JOIN이 항상 실패, SM 클레임의
            # labor item이 labor_time_mismatch_jlr/total_labor_cost_outlier_jlr 등
            # 모든 하류 검증에서 완전히 누락되고 있었음. category suffix 추가로 수정.
            pl.concat_str(
                [pl.lit(Customer.JLR), pl.col("VIN"), pl.col("Wr_Label"), pl.col("claim_category"), pl.col(ClaimLaborItem.labor_code)],
                separator="-",
            ).alias(ClaimLaborItem.claim_labor_item_pk),
            pl.concat_str(
                [pl.lit(Customer.JLR), pl.col("VIN"), pl.col("Wr_Label"), pl.col("claim_category")],
                separator="-",
            ).alias(ClaimLaborItem.claim_pk),
            pl.col("VIN").alias(ClaimLaborItem.vin),
            pl.lit(Customer.JLR).alias(ClaimLaborItem.customer_id),
            pl.col(ClaimLaborItem.labor_code),
            pl.lit(None).cast(pl.Utf8).alias(ClaimLaborItem.labor_description),
            pl.col("Labor_Hour").alias(ClaimLaborItem.labor_hours),
            pl.col("Labor_Cost").alias(ClaimLaborItem.labor_cost),
            pl.col("cost_per_hour").alias(ClaimLaborItem.cost_per_hour),
            pl.lit("GBP").cast(pl.Utf8).alias(ClaimLaborItem.currency_code),
            pl.lit(1.30).cast(pl.Float64).alias(ClaimLaborItem.exchange_rate_to_usd),
            (pl.col("Labor_Cost") * pl.lit(1.30)).alias(ClaimLaborItem.labor_cost_usd),
            pl.lit(None).cast(pl.Date).alias(ClaimLaborItem.paid_date),
            pl.col("_tf").alias(ClaimLaborItem.technical_factor),
            (pl.col("Labor_Cost") * pl.col("_tf")).alias(ClaimLaborItem.labor_cost_tf),
            (pl.col("Labor_Cost") * pl.lit(1.30) * pl.col("_tf")).alias(ClaimLaborItem.labor_cost_usd_tf),
            pl.coalesce([
                pl.col("vehicle_name").str.extract(r"\(([^)]+)\)", 1),
                pl.lit(_JLR_PROJECT_FALLBACK),
            ]).alias(ClaimLaborItem.project),
            pl.col("Replacement_Type").alias(ClaimLaborItem.component),
        )
    )

    # -----------------------------------------------------------
    # 3. Pack: Claim_ID-based labor items (always 'labor_pack')
    # -----------------------------------------------------------
    pack_df = (
        pack_enriched.polars(lazy=True)
        .with_columns(
            pl.col("Labor_Hour").cast(pl.Float64, strict=False),
            pl.col("Labor_Cost").cast(pl.Float64, strict=False),
        )
        .group_by(["Claim_ID", "claim_category"])  # Phase 4: Mixed Claim 분리
        .agg(
            pl.first("VIN"),
            pl.first("vehicle_name"),
            pl.first("Labor_Hour"),
            pl.first("Labor_Cost"),
            pl.first("technical_factor"),
            pl.first("Replacement_Type"),
        )
        .with_columns(
            pl.when(
                pl.col("Labor_Hour").is_not_null() & pl.col("Labor_Cost").is_not_null() & (pl.col("Labor_Hour") != 0)
            )
            .then(pl.col("Labor_Cost") / pl.col("Labor_Hour"))
            .otherwise(None)
            .alias("cost_per_hour"),
            (pl.col("technical_factor") / 100.0).alias("_tf"),
            # Pack → 항상 labor_pack
            pl.lit("labor_pack").alias(ClaimLaborItem.labor_code),
        )
        .select(
            pl.concat_str(
                [pl.lit(Customer.JLR), pl.col("VIN"), pl.col("Claim_ID"), pl.col("claim_category"), pl.col(ClaimLaborItem.labor_code)],
                separator="-",
            ).alias(ClaimLaborItem.claim_labor_item_pk),  # Phase 4: Pack category 추가
            pl.concat_str(
                [pl.lit(Customer.JLR), pl.col("VIN"), pl.col("Claim_ID"), pl.col("claim_category")],
                separator="-",
            ).alias(ClaimLaborItem.claim_pk),  # Phase 4: Pack category suffix 추가
            pl.col("VIN").alias(ClaimLaborItem.vin),
            pl.lit(Customer.JLR).alias(ClaimLaborItem.customer_id),
            pl.col(ClaimLaborItem.labor_code),
            pl.lit(None).cast(pl.Utf8).alias(ClaimLaborItem.labor_description),
            pl.col("Labor_Hour").alias(ClaimLaborItem.labor_hours),
            pl.col("Labor_Cost").alias(ClaimLaborItem.labor_cost),
            pl.col("cost_per_hour").alias(ClaimLaborItem.cost_per_hour),
            pl.lit("GBP").cast(pl.Utf8).alias(ClaimLaborItem.currency_code),
            pl.lit(1.30).cast(pl.Float64).alias(ClaimLaborItem.exchange_rate_to_usd),
            (pl.col("Labor_Cost") * pl.lit(1.30)).alias(ClaimLaborItem.labor_cost_usd),
            pl.lit(None).cast(pl.Date).alias(ClaimLaborItem.paid_date),
            pl.col("_tf").alias(ClaimLaborItem.technical_factor),
            (pl.col("Labor_Cost") * pl.col("_tf")).alias(ClaimLaborItem.labor_cost_tf),
            (pl.col("Labor_Cost") * pl.lit(1.30) * pl.col("_tf")).alias(ClaimLaborItem.labor_cost_usd_tf),
            pl.coalesce([
                pl.col("vehicle_name").str.extract(r"\(([^)]+)\)", 1),
                pl.lit(_JLR_PROJECT_FALLBACK),
            ]).alias(ClaimLaborItem.project),
            pl.col("Replacement_Type").alias(ClaimLaborItem.component),
        )
    )

    # -----------------------------------------------------------
    # 4. Merge QTR + SM + Pack
    # -----------------------------------------------------------
    frames = [qtr_df.collect()]
    sm_collected = sm_enriched.polars()
    if not sm_collected.is_empty():
        frames.append(sm_df.collect())
    pack_collected = pack_enriched.polars()
    if not pack_collected.is_empty():
        frames.append(pack_df.collect())
    result = pl.concat(frames) if len(frames) > 1 else frames[0]
    output_dataset.write_table(result)
