"""
JLR Invoice Flagged Table (Test: MRMAQTR260331)
================================================
jlr_module_invoice_raw의 모든 컬럼 뒤에 JLR 검증 룰별 flag 컬럼을 추가한 데이터셋.

조인 경로:
  jlr_module_invoice_raw (VIN + Claim_Number)
    → claim_pk = 'JLR-' + VIN + '-' + Claim_Number
    → Claim Validation Result (flagged_entity_pks 배열 내 claim_pk 포함 여부)

출력 컬럼:
  - 원본 컬럼 전체 (jlr_module_invoice_raw)
  - claim_pk (내부 조인 키, 참고용으로 추가)
  - 룰별 flag 컬럼 18개 (True/False):
      flag_claim_missing_info
      flag_claim_warranty_out
      flag_supplier_part_warranty_out
      flag_labor_cost_cancelled
      flag_total_labor_cost_outlier_jlr
      flag_labor_cost_oldcap_jlr
      flag_labor_time_mismatch_jlr
      flag_handling_cost_reduction_pack_jlr
      flag_extra_cost_duplicate
      flag_extra_cost_cancelled
      flag_extra_cost_cap_critical_jlr
      flag_extra_cost_outlier
      flag_lid_cost_reduction_jlr
      flag_part_cost_cancelled
      flag_pack_50_50_reduction_jlr
      flag_part_cost_duplicate
      flag_part_cost_outlier
      flag_pack_cost_correction_jlr
"""

import polars as pl
from transforms.api import transform, Input, Output

# JLR에 존재하는 18개 검증 룰 목록
JLR_RULES = [
    "claim_missing_info",
    "claim_warranty_out",
    "supplier_part_warranty_out",
    "labor_cost_cancelled",
    "total_labor_cost_outlier_jlr",
    "labor_cost_oldcap_jlr",
    "labor_time_mismatch_jlr",
    "handling_cost_reduction_pack_jlr",
    "extra_cost_duplicate",
    "extra_cost_cancelled",
    "extra_cost_cap_critical_jlr",
    "extra_cost_outlier",
    "lid_cost_reduction_jlr",
    "part_cost_cancelled",
    "pack_50_50_reduction_jlr",
    "part_cost_duplicate",
    "part_cost_outlier",
    "pack_cost_correction_jlr",
]

# 테스트 대상 인보이스 ID
TARGET_INVOICE_ID = "MRMAQTR260331"


@transform.using(
    raw_invoice=Input("ri.foundry.main.dataset.82b4730d-1ca9-434a-8609-078225bc086e"),
    validation_result=Input("ri.foundry.main.dataset.f6343fe3-21bd-4cd6-adc2-5542fbd40176"),
    output=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing"
        "/Datasets/Customers/JLR/1-1) Invoice Parser/(X) test"
        "/jlr_invoice_flagged_260331"
    ),
)
def compute(raw_invoice, validation_result, output):
    # -------------------------------------------------------------------------
    # 1. 원본 인보이스 Raw 로드 (260331 필터)
    # -------------------------------------------------------------------------
    df_raw = raw_invoice.polars(lazy=False).filter(
        pl.col("_invoice_id") == TARGET_INVOICE_ID
    )

    # claim_pk 파생: 'JLR-{VIN}-{Claim_Number}'
    # VIN 또는 Claim_Number가 null인 경우 빈 문자열로 처리
    df_raw = df_raw.with_columns(
        pl.concat_str(
            [
                pl.lit("JLR-"),
                pl.col("VIN").fill_null(""),
                pl.lit("-"),
                pl.col("Claim_Number").fill_null(""),
            ]
        ).alias("claim_pk")
    )

    # -------------------------------------------------------------------------
    # 2. 검증 결과 로드 (JLR만 필터) — flagged_entity_pks 배열 explode
    # -------------------------------------------------------------------------
    df_val = validation_result.polars(lazy=False).filter(
        pl.col("repair_event_pk").str.starts_with("JLR-")
        & pl.col("is_flagged")
    )

    # flagged_entity_pks 배열을 explode하여 entity_pk 단위로 펼침
    df_val_exploded = (
        df_val
        .select(["validation_type", "flagged_entity_pks"])
        .explode("flagged_entity_pks")
        .rename({"flagged_entity_pks": "entity_pk"})
        .filter(pl.col("entity_pk").is_not_null() & (pl.col("entity_pk") != ""))
    )

    # -------------------------------------------------------------------------
    # 3. Pivot: entity_pk × validation_type → 컬럼별 True/False
    #    entity_pk 하나에 여러 룰이 flagged될 수 있으므로 pivot 사용
    # -------------------------------------------------------------------------
    # 각 (entity_pk, validation_type) 조합을 True로 마킹
    df_val_exploded = df_val_exploded.with_columns(
        pl.lit(True).alias("is_flagged")
    )

    # Pivot: 행=entity_pk, 열=validation_type, 값=is_flagged
    df_pivot = df_val_exploded.pivot(
        index="entity_pk",
        on="validation_type",
        values="is_flagged",
        aggregate_function="first",
    )

    # 존재하지 않는 룰 컬럼은 False로 채움 (일부 룰이 해당 인보이스에 없을 수 있음)
    existing_rule_cols = set(df_pivot.columns) - {"entity_pk"}
    for rule in JLR_RULES:
        flag_col = f"flag_{rule}"
        if rule in existing_rule_cols:
            df_pivot = df_pivot.rename({rule: flag_col})
        else:
            df_pivot = df_pivot.with_columns(pl.lit(False).alias(flag_col))

    # 최종 flag 컬럼 목록
    flag_cols = [f"flag_{rule}" for rule in JLR_RULES]

    # null → False 변환 (pivot 후 일부 셀이 null일 수 있음)
    df_pivot = df_pivot.with_columns(
        [pl.col(c).fill_null(False) for c in flag_cols]
    )

    # entity_pk 컬럼만 유지 (조인 키)
    df_pivot = df_pivot.select(["entity_pk"] + flag_cols)

    # -------------------------------------------------------------------------
    # 4. 원본 raw와 Left Join (claim_pk = entity_pk)
    # -------------------------------------------------------------------------
    df_result = df_raw.join(
        df_pivot,
        left_on="claim_pk",
        right_on="entity_pk",
        how="left",
    )

    # join 후 flag 컬럼 null → False 처리
    df_result = df_result.with_columns(
        [pl.col(c).fill_null(False) for c in flag_cols]
    )

    output.write_table(df_result)
