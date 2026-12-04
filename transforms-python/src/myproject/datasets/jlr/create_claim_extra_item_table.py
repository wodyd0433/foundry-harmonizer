"""JLR Claim Extra Item — Merge Quarterly + Sample Market extra cost items (unpivot)."""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.customer import Customer
from ...schemas.claim_extra_item import ClaimExtraItem

# Large Repair 분류 기준 Part Number 목록 (2025- 인보이스 기준)
# 해당 파트가 포함된 클레임의 extra_code에 '_module' suffix 적용, 그 외는 '_part'
# 목적: Extra Cost Outlier 통계를 대형/소형 수리로 분리하여 임계값 왜곡 방지
_LARGE_PART_NUMBERS = [
    "T4K8155",   # BASE AND FRAME ASSEMBLY- HIGH VOLTAGE BATTERY
    "T4K14339",  # BASE PLATE ASSEMBLY - BATTERY ELECTRICAL MODULE
    "T4K14338",  # BATTERY ELECTRICAL MODULE ASSEMBLY
    "T4K14340",  # BATTERY ELECTRICAL MODULE
    "T4K8506",   # BATTERY ELECTRICAL MODULE (구형 PN)
    "431123460", # BATTERY MODULE - BATTERY ELECTRIC VEHICLE
]

# 2026+ 인보이스 확장 PN 목록 (기존 목록 + 신규 PN)
# T4K17608/T4K4888: NAS/유럽 신규 포맷에서 등장한 BATTERY MODULE PN → 과탐지 방지
# Labor item 과 동일 기준 (옵션 B 통일)
_LARGE_PART_NUMBERS_2026 = _LARGE_PART_NUMBERS + [
    "T4K17608",  # BATTERY MODULE - BATTERY ELECTRIC VEHICLE (NAS 신규 PN)
    "T4K4888",   # BATTERY MODULE - BATTERY ELECTRIC VEHICLE (유럽 신규 PN)
]
_INVOICE_YEAR_2026 = "26"  # inv_invoice_id[7:9] >= "26"

# 2026-10 fix: project 필드가 미등록 VIN(vehicle_name 미확인) 클레임에서 null로
# 떨어지던 버그 수정 — create_warranty_table.py는 이미
# coalesce([vehicle_name 추출, lit("X590")])로 fallback을 적용하는데, 이 파일은
# fallback 없이 추출값을 그대로 썼음. 그 결과 Claim Extra Item.project가 null인
# 클레임은 Claim Validation(customer_id, project) 구독 필터(INNER JOIN)에서
# 전부 조용히 탈락함(2026-10 JLR SM 2026 검증 세션에서 발견, create_claim_labor_item_table.py와
# 동일 패턴 — 상세 근거는 그 파일 주석 참고). Warranty Claim과 동일하게 X590 폴백 추가.
_JLR_PROJECT_FALLBACK = "X590"

# Quarterly extra cost columns
_QTR_EXTRA_COLS = [
    "Logistic",
    "Landing",
    "Handling",
    "Sundry",
    "Market_Specific_VAT",
    "Associate",
    "Mark_up",
]
# Sample Market extra cost columns
# 2026-12-03: "Sundry" 추가 — create_warranty_table.py의 SM extra_cost 합산(_SM_EXTRA_COLS)에는 이미 Sundry가 포함돼
# (SM 인보이스는 포맷마다 Sundry 또는 Miscellaneous 한쪽만 값이 있어 이중 집계 없음) Warranty Claim.extra_cost와
# Claim Extra Item 합계가 SM1(MRMASM260604) £1,413.55, 832(MRMASM260207) £1,004.50, MRMASM241231 £94.22 어긋나
# QMS Export Debit 검산(RECONCILIATION_FAILED)이 실패했다.
_SM_EXTRA_COLS = ["Handling", "Miscellaneous", "Sundry"]


def _build_extra_items(
    df: pl.LazyFrame,
    claim_id_col: str,
    vehicle_name_col: str,
    extra_cols: list[str],
) -> pl.DataFrame:
    """Unpivot extra cost columns into rows, filtering out zero-cost entries.

    extra_code suffix 규칙:
      - 2026+ 인보이스 (inv_invoice_id 7~8번째 자리 >= '26'):
          클레임 내 Part_Description에 'BATTERY ELECTRIC VEHICLE' 포함 → '_module'
          (labor item v2.6.5와 동일 기준 — T4K17608 등 신규 PN 과탐지 방지)
      - 2025- 인보이스:
          클레임 내 Part_Code 중 하나라도 _LARGE_PART_NUMBERS 포함 → '_module'
      - 그 외 → '_part'
    예) Handling → 'Handling_module' or 'Handling_part'
    """
    agg_exprs = [pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0).sum().alias(c) for c in extra_cols]

    # 2026+ 인보이스 여부 판단: inv_invoice_id[7:9] >= '26'
    # 예) MRMAQTR260331 → "26" / MRMAQTR251231 → "25"
    # 2026+: 확장 PN 목록 (_LARGE_PART_NUMBERS_2026 = 기존 + T4K17608/T4K4888)
    # 2025-: 기존 PN 목록 (_LARGE_PART_NUMBERS)
    _is_2026_plus = (
        pl.col("inv_invoice_id").is_not_null()
        & (pl.col("inv_invoice_id").str.slice(7, 2).fill_null("00") >= _INVOICE_YEAR_2026)
    )
    _large_by_pn_2026 = pl.col("Part_Code").is_in(_LARGE_PART_NUMBERS_2026)
    _large_by_pn_2025 = pl.col("Part_Code").is_in(_LARGE_PART_NUMBERS)

    claim_extra = df.group_by([claim_id_col, "claim_category"]).agg(  # Phase 4: Mixed Claim 분리
        pl.first("VIN"),
        pl.first(vehicle_name_col).alias("_vehicle_name"),
        pl.first("technical_factor"),
        pl.first("Replacement_Type").alias("_replacement_type"),
        pl.first("inv_invoice_id").alias("_inv_invoice_id"),  # Sundry 2026+ 분기용
        # row별 조건으로 large repair 여부 계산 → 클레임 내 하나라도 True면 True
        pl.when(_is_2026_plus)
          .then(_large_by_pn_2026)
          .otherwise(_large_by_pn_2025)
          .any()
          .alias("_claim_has_large"),
        *agg_exprs,
    )

    # 2026+ 여부 (claim 단위, Sundry suffix 결정에 사용)
    _inv_is_2026_plus = (
        pl.col("_inv_invoice_id").is_not_null()
        & (pl.col("_inv_invoice_id").str.slice(7, 2).fill_null("00") >= _INVOICE_YEAR_2026)
    )

    frames = []
    for col_name in extra_cols:
        # Sundry 2026+: _module/_part 구분 없이 단일 코드 "Sundry" 사용
        # 배경: Sundry_module 상한(£310) < Sundry_part 상한 → 통계 역전 발생
        #       대형/소형 수리 구분이 Sundry 비용 수준을 설명하지 못함 (2026+ 확인)
        # 2025-: 기존 Sundry_module/Sundry_part 유지
        if col_name == "Sundry":
            extra_code_expr = (
                pl.when(_inv_is_2026_plus)
                .then(pl.lit("Sundry"))                       # 2026+: 통합 코드
                .when(pl.col("_claim_has_large"))
                .then(pl.lit("Sundry_module"))                 # 2025-: 대형
                .otherwise(pl.lit("Sundry_part"))             # 2025-: 소형
            )
            extra_desc_expr = (
                pl.when(_inv_is_2026_plus)
                .then(pl.lit("Sundry (Battery Service)"))
                .when(pl.col("_claim_has_large"))
                .then(pl.lit("Sundry (Module Repair)"))
                .otherwise(pl.lit("Sundry (Part Repair)"))
            )
        else:
            extra_code_expr = (
                pl.when(pl.col("_claim_has_large"))
                .then(pl.lit(col_name + "_module"))
                .otherwise(pl.lit(col_name + "_part"))
            )
            extra_desc_expr = (
                pl.when(pl.col("_claim_has_large"))
                .then(pl.lit(col_name.replace("_", " ") + " (Module Repair)"))
                .otherwise(pl.lit(col_name.replace("_", " ") + " (Part Repair)"))
            )

        frame = claim_extra.select(
            pl.concat_str(
                [
                    pl.lit(Customer.JLR + "-"),
                    pl.col("VIN"),
                    pl.lit("-"),
                    pl.col(claim_id_col),
                    pl.lit("-"),
                    pl.col("claim_category"),  # Phase 4: category 추가
                    pl.lit(f"-extra-{col_name}"),
                ]
            ).alias(ClaimExtraItem.claim_extra_item_pk),
            pl.concat_str(
                [
                    pl.lit(Customer.JLR + "-"),
                    pl.col("VIN"),
                    pl.lit("-"),
                    pl.col(claim_id_col),
                    pl.lit("-"),
                    pl.col("claim_category"),  # Phase 4: category suffix 추가
                ]
            ).alias(ClaimExtraItem.claim_pk),
            pl.col("VIN").alias(ClaimExtraItem.vin),
            pl.lit(Customer.JLR).alias(ClaimExtraItem.customer_id),
            extra_code_expr.alias(ClaimExtraItem.extra_code),
            extra_desc_expr.alias(ClaimExtraItem.extra_description),
            pl.col(col_name).alias(ClaimExtraItem.extra_cost),
            pl.lit("GBP").cast(pl.Utf8).alias(ClaimExtraItem.currency_code),
            pl.lit(1.30).cast(pl.Float64).alias(ClaimExtraItem.exchange_rate_to_usd),
            (pl.col(col_name) * pl.lit(1.30)).alias(ClaimExtraItem.extra_cost_usd),
            pl.lit(None).cast(pl.Date).alias(ClaimExtraItem.paid_date),
            (pl.col("technical_factor") / 100.0).alias(ClaimExtraItem.technical_factor),
            (pl.col(col_name) * (pl.col("technical_factor") / 100.0)).alias(ClaimExtraItem.extra_cost_tf),
            (pl.col(col_name) * pl.lit(1.30) * (pl.col("technical_factor") / 100.0)).alias(
                ClaimExtraItem.extra_cost_usd_tf
            ),
            pl.coalesce([
                pl.col("_vehicle_name").str.extract(r"\(([^)]+)\)", 1),
                pl.lit(_JLR_PROJECT_FALLBACK),
            ]).alias(ClaimExtraItem.project),
            pl.col("_replacement_type").alias(ClaimExtraItem.component),
        ).filter(pl.col(ClaimExtraItem.extra_cost) != 0.0)
        frames.append(frame)

    return pl.concat([f.collect() for f in frames])


def _build_pack_extra_items(
    df: pl.LazyFrame,
    claim_id_col: str,
    vehicle_name_col: str,
    extra_cols: list[str],
) -> pl.DataFrame:
    """Pack 전용: extra_code에 항상 '_pack' suffix 적용.

    Pack은 전체 배터리 팩 교체이므로 module/part 구분 없이
    별도의 '_pack' 카테고리로 분리하여 통계 왜곡 방지.
    """
    agg_exprs = [pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0).sum().alias(c) for c in extra_cols]

    # Phase 4 fix: Pack도 claim_category 포함하여 group_by (QTR과 동일)
    claim_extra = df.group_by([claim_id_col, "claim_category"]).agg(
        pl.first("VIN"),
        pl.first(vehicle_name_col).alias("_vehicle_name"),
        pl.first("technical_factor"),
        pl.first("Replacement_Type").alias("_replacement_type"),
        *agg_exprs,
    )

    frames = []
    for col_name in extra_cols:
        frame = claim_extra.select(
            # Phase 4 fix: claim_pk에 claim_category suffix 추가
            pl.concat_str(
                [
                    pl.lit(Customer.JLR + "-"),
                    pl.col("VIN"),
                    pl.lit("-"),
                    pl.col(claim_id_col),
                    pl.lit("-"),
                    pl.col("claim_category"),
                    pl.lit(f"-extra-{col_name}"),
                ]
            ).alias(ClaimExtraItem.claim_extra_item_pk),
            pl.concat_str(
                [
                    pl.lit(Customer.JLR + "-"),
                    pl.col("VIN"),
                    pl.lit("-"),
                    pl.col(claim_id_col),
                    pl.lit("-"),
                    pl.col("claim_category"),
                ]
            ).alias(ClaimExtraItem.claim_pk),
            pl.col("VIN").alias(ClaimExtraItem.vin),
            pl.lit(Customer.JLR).alias(ClaimExtraItem.customer_id),
            # Pack → 항상 '{col}_pack'
            pl.lit(col_name + "_pack").alias(ClaimExtraItem.extra_code),
            pl.lit(col_name.replace("_", " ") + " (Pack Repair)").alias(ClaimExtraItem.extra_description),
            pl.col(col_name).alias(ClaimExtraItem.extra_cost),
            pl.lit("GBP").cast(pl.Utf8).alias(ClaimExtraItem.currency_code),
            pl.lit(1.30).cast(pl.Float64).alias(ClaimExtraItem.exchange_rate_to_usd),
            (pl.col(col_name) * pl.lit(1.30)).alias(ClaimExtraItem.extra_cost_usd),
            pl.lit(None).cast(pl.Date).alias(ClaimExtraItem.paid_date),
            (pl.col("technical_factor") / 100.0).alias(ClaimExtraItem.technical_factor),
            (pl.col(col_name) * (pl.col("technical_factor") / 100.0)).alias(ClaimExtraItem.extra_cost_tf),
            (pl.col(col_name) * pl.lit(1.30) * (pl.col("technical_factor") / 100.0)).alias(
                ClaimExtraItem.extra_cost_usd_tf
            ),
            pl.coalesce([
                pl.col("_vehicle_name").str.extract(r"\(([^)]+)\)", 1),
                pl.lit(_JLR_PROJECT_FALLBACK),
            ]).alias(ClaimExtraItem.project),
            pl.col("_replacement_type").alias(ClaimExtraItem.component),
        ).filter(pl.col(ClaimExtraItem.extra_cost) != 0.0)
        frames.append(frame)

    return pl.concat([f.collect() for f in frames])


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.31f5192f-d641-4d48-a9c1-80a8de048148",
        checks=ClaimExtraItem.checks(),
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
    # 1. Quarterly extra items (Claim_ID based)
    # -----------------------------------------------------------
    qtr_result = _build_extra_items(
        qtr_enriched.polars(lazy=True),
        "Claim_ID",
        "vehicle_name",
        _QTR_EXTRA_COLS,
    )

    # -----------------------------------------------------------
    # 2. Sample Market extra items (Wr_Label based) — SM 없으면 스킵
    # SM Part_Code = 431123460 (BATTERY MODULE) → 항상 Large → '_module' suffix
    # -----------------------------------------------------------
    frames = [qtr_result]
    sm_collected = sm_enriched.polars()
    if not sm_collected.is_empty():
        sm_result = _build_extra_items(
            sm_enriched.polars(lazy=True),
            "Wr_Label",
            "vehicle_name",
            _SM_EXTRA_COLS,
        )
        frames.append(sm_result)

    # -----------------------------------------------------------
    # 3. Pack extra items (Claim_ID based, always '_pack' suffix)
    # Pack은 전체 배터리 팩 교체 → module/part 구분 불필요 → 고정 '_pack' suffix
    # -----------------------------------------------------------
    pack_collected = pack_enriched.polars()
    if not pack_collected.is_empty():
        pack_result = _build_pack_extra_items(
            pack_enriched.polars(lazy=True),
            "Claim_ID",
            "vehicle_name",
            _QTR_EXTRA_COLS,
        )
        # Pack 우선 처리: QTR에서 Pack과 동일한 기본 클레임(VIN+ClaimID)의 extra 아이템 제거
        # Phase 4: claim_pk에 category suffix가 붙으므로 base_pk(category 제외)로 비교
        # str.replace(r"-[^-]+$", "") → "JLR-VIN-ClaimID-category" → "JLR-VIN-ClaimID"
        _base_pk_expr = pl.col(ClaimExtraItem.claim_pk).str.replace(r"-[^-]+$", "")
        pack_base_pks = (
            pack_result
            .with_columns(_base_pk_expr.alias("_base_pk"))
            ["_base_pk"].unique().to_list()
        )
        frames[0] = (
            frames[0]
            .with_columns(_base_pk_expr.alias("_base_pk"))
            .filter(~pl.col("_base_pk").is_in(pack_base_pks))
            .drop("_base_pk")
        )
        frames.append(pack_result)

    result = pl.concat(frames) if len(frames) > 1 else frames[0]
    output_dataset.write_table(result)
