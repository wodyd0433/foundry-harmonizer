"""JLR Claim Extra Item — Merge Quarterly + Sample Market extra cost items (unpivot)."""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.customer import Customer
from ...schemas.claim_extra_item import ClaimExtraItem

# Large Repair 분류 기준 Part Number 목록 (2025- 인보이스 적용)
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

# 2026+ 인보이스 Large Repair 판별 키워드 (v2.6.5 labor item 기준과 동일)
# Part_Code 리스트 대신 Part_Description 기준 사용:
# - T4K17608 등 신규 PN이 _LARGE_PART_NUMBERS에 미포함 → Handling_part 과탐지 69건 확인
# - create_claim_labor_item_table.py v2.6.5와 동일 기준으로 통일
_BEV_DESCRIPTION_KEYWORD = "BATTERY ELECTRIC VEHICLE"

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
_SM_EXTRA_COLS = ["Handling", "Miscellaneous"]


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

    # 2026+ 인보이스 여부 판단: inv_invoice_id 7~8번째 자리(0-indexed) >= '26'
    # 예) MRMAQTR260331 → slice(7,2) = "26"  /  MRMAQTR251231 → "25"
    # row별 large repair 여부를 먼저 계산한 뒤 any()로 클레임 단위로 집계
    # (LazyFrame에서 .with_columns() post-agg 체이닝 대신 agg 내부 row별 조건 사용 — 더 안정적)
    _is_2026_plus = (
        pl.col("inv_invoice_id").is_not_null()
        & (pl.col("inv_invoice_id").str.slice(7, 2).fill_null("00") >= "26")
    )
    _large_by_desc = pl.col("Part_Description").str.contains(_BEV_DESCRIPTION_KEYWORD).fill_null(False)
    _large_by_pn   = pl.col("Part_Code").is_in(_LARGE_PART_NUMBERS)

    claim_extra = df.group_by(claim_id_col).agg(
        pl.first("VIN"),
        pl.first(vehicle_name_col).alias("_vehicle_name"),
        pl.first("technical_factor"),
        pl.first("Replacement_Type").alias("_replacement_type"),
        # row별 조건으로 large repair 여부 계산 → 클레임 내 하나라도 True면 True
        pl.when(_is_2026_plus)
          .then(_large_by_desc)
          .otherwise(_large_by_pn)
          .any()
          .alias("_claim_has_large"),
        *agg_exprs,
    )

    frames = []
    for col_name in extra_cols:
        frame = claim_extra.select(
            pl.concat_str(
                [
                    pl.lit(Customer.JLR + "-"),
                    pl.col("VIN"),
                    pl.lit("-"),
                    pl.col(claim_id_col),
                    pl.lit(f"-extra-{col_name}"),
                ]
            ).alias(ClaimExtraItem.claim_extra_item_pk),
            pl.concat_str(
                [
                    pl.lit(Customer.JLR + "-"),
                    pl.col("VIN"),
                    pl.lit("-"),
                    pl.col(claim_id_col),
                ]
            ).alias(ClaimExtraItem.claim_pk),
            pl.col("VIN").alias(ClaimExtraItem.vin),
            pl.lit(Customer.JLR).alias(ClaimExtraItem.customer_id),
            # Large Repair → '{col}_module', Small Repair → '{col}_part'
            pl.when(pl.col("_claim_has_large"))
            .then(pl.lit(col_name + "_module"))
            .otherwise(pl.lit(col_name + "_part"))
            .alias(ClaimExtraItem.extra_code),
            pl.when(pl.col("_claim_has_large"))
            .then(pl.lit(col_name.replace("_", " ") + " (Module Repair)"))
            .otherwise(pl.lit(col_name.replace("_", " ") + " (Part Repair)"))
            .alias(ClaimExtraItem.extra_description),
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
            pl.col("_vehicle_name").str.extract(r"\(([^)]+)\)", 1).alias(ClaimExtraItem.project),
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

    claim_extra = df.group_by(claim_id_col).agg(
        pl.first("VIN"),
        pl.first(vehicle_name_col).alias("_vehicle_name"),
        pl.first("technical_factor"),
        pl.first("Replacement_Type").alias("_replacement_type"),
        *agg_exprs,
    )

    frames = []
    for col_name in extra_cols:
        frame = claim_extra.select(
            pl.concat_str(
                [
                    pl.lit(Customer.JLR + "-"),
                    pl.col("VIN"),
                    pl.lit("-"),
                    pl.col(claim_id_col),
                    pl.lit(f"-extra-{col_name}"),
                ]
            ).alias(ClaimExtraItem.claim_extra_item_pk),
            pl.concat_str(
                [
                    pl.lit(Customer.JLR + "-"),
                    pl.col("VIN"),
                    pl.lit("-"),
                    pl.col(claim_id_col),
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
            pl.col("_vehicle_name").str.extract(r"\(([^)]+)\)", 1).alias(ClaimExtraItem.project),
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
        # Pack 우선 처리: QTR에서 Pack과 동일한 claim_pk(VIN+Claim_ID)의 extra 아이템 제거
        # claim_extra_item_pk = JLR-{VIN}-{Claim_ID}-extra-{col} 형식이므로
        # 동일 Claim_ID+VIN이 QTR과 Pack에 모두 있으면 PK 충돌 발생
        # Warranty Claim/Claim Part Item과 동일하게 Pack 버전 우선 유지
        pack_claim_pks = pack_result[ClaimExtraItem.claim_pk].unique().to_list()
        frames[0] = frames[0].filter(~pl.col(ClaimExtraItem.claim_pk).is_in(pack_claim_pks))
        frames.append(pack_result)

    result = pl.concat(frames) if len(frames) > 1 else frames[0]
    output_dataset.write_table(result)
