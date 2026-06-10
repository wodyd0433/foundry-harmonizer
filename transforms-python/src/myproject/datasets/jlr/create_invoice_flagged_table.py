"""
JLR Invoice Flagged Table (Test: MRMAQTR260331)
================================================
jlr_module_invoice_raw의 모든 컬럼 뒤에 JLR 검증 룰별 flag 컬럼을 추가한 데이터셋.

조인 경로:
  jlr_module_invoice_raw (VIN + Claim_Number)
    → claim_pk = 'JLR-' + VIN + '-' + Claim_Number
    → Claim Validation Result (entity_pk → claim_pk 변환 후 매칭)

entity_pk 형식별 claim_pk 변환 규칙:
  1. warranty_claim / labor_time_mismatch 형식:
       JLR-{VIN}-{claim_id}  →  claim_pk 그대로 사용
  2. claim_extra_item 형식:
       JLR-{VIN}-{claim_id}-extra-{code}  →  '-extra-' 이전을 claim_pk로 추출
  3. claim_part_item 형식:
       JLR-{VIN}-{claim_id}-part-{code}   →  '-part-' 이전을 claim_pk로 추출
  4. repair_event_pk 형식 (total_labor_cost_outlier_jlr 등):
       JLR-{VIN}-{YYYY-MM-DD}  →  repair_event_pk로 JLR Warranty Claim 조인 후 claim_pk 확장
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

TARGET_INVOICE_ID = "MRMAQTR260331"


@transform.using(
    raw_invoice=Input("ri.foundry.main.dataset.82b4730d-1ca9-434a-8609-078225bc086e"),
    validation_result=Input("ri.foundry.main.dataset.f6343fe3-21bd-4cd6-adc2-5542fbd40176"),
    warranty_claim=Input("ri.foundry.main.dataset.b6938b84-01bb-4e32-a575-94cae12f777e"),
    output=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing"
        "/Datasets/Customers/JLR/1-1) Invoice Parser/(X) test"
        "/jlr_invoice_flagged_260331"
    ),
)
def compute(raw_invoice, validation_result, warranty_claim, output):
    # -------------------------------------------------------------------------
    # 1. 원본 인보이스 Raw 로드 (260331 필터) + claim_pk 파생
    # -------------------------------------------------------------------------
    df_raw = raw_invoice.polars(lazy=False).filter(
        pl.col("_invoice_id") == TARGET_INVOICE_ID
    ).with_columns(
        pl.concat_str(
            [pl.lit("JLR-"), pl.col("VIN").fill_null(""), pl.lit("-"), pl.col("Claim_Number").fill_null("")]
        ).alias("claim_pk")
    )

    # -------------------------------------------------------------------------
    # 2. repair_event_pk → claim_pk 매핑 테이블 (repair_event_pk 형식 룰 처리용)
    #    MRMAQTR260331에 속하는 claim만 로드
    # -------------------------------------------------------------------------
    df_wc = (
        warranty_claim.polars(lazy=False)
        .filter(pl.col("invoice_id") == TARGET_INVOICE_ID)
        .select(["claim_pk", "repair_event_pk"])
    )

    # -------------------------------------------------------------------------
    # 3. Claim Validation Result 로드 → flagged_entity_pks explode
    # -------------------------------------------------------------------------
    df_val = (
        validation_result.polars(lazy=False)
        .filter(
            pl.col("repair_event_pk").str.starts_with("JLR-") & pl.col("is_flagged")
        )
        .select(["validation_type", "flagged_entity_pks"])
        .explode("flagged_entity_pks")
        .rename({"flagged_entity_pks": "entity_pk"})
        .filter(pl.col("entity_pk").is_not_null() & (pl.col("entity_pk") != ""))
    )

    # -------------------------------------------------------------------------
    # 4. entity_pk → claim_pk 변환
    #    형식에 따라 다른 처리:
    #      A) '-extra-' 포함: JLR-{VIN}-{claim_id}-extra-{code} → 앞부분 추출
    #      B) '-part-' 포함:  JLR-{VIN}-{claim_id}-part-{code}  → 앞부분 추출
    #      C) 날짜 형식 종료: JLR-{VIN}-{YYYY-MM-DD} = repair_event_pk → 별도 처리
    #      D) 그 외:           JLR-{VIN}-{claim_id} = claim_pk 직접 사용
    # -------------------------------------------------------------------------
    df_val = df_val.with_columns([
        # 형식 판별
        # A: claim_extra_item → JLR-{VIN}-{claim_id}-extra-{code}
        pl.col("entity_pk").str.contains("-extra-").alias("has_extra"),
        # B: claim_part_item  → JLR-{VIN}-{claim_id}-{part_number}-part (끝에 -part)
        pl.col("entity_pk").str.ends_with("-part").alias("has_part"),
        # C: repair_event_pk  → JLR-{VIN}-{YYYY-MM-DD}
        pl.col("entity_pk").str.contains(r"-\d{4}-\d{2}-\d{2}$").alias("is_repair_event"),
    ]).with_columns(
        # claim_pk 추출
        pl.when(pl.col("has_extra"))
          # A: -extra- 이전 부분이 claim_pk
          .then(pl.col("entity_pk").str.extract(r"^(.*?)-extra-", 1))
          .when(pl.col("has_part"))
          # B: 끝에서 두 세그먼트(-{part_number}-part) 제거
          #    패턴: ^(.*)-[^-]+-part$ → greedy match로 마지막 -{part_number} 제거
          .then(pl.col("entity_pk").str.extract(r"^(.*)-[^-]+-part$", 1))
          .when(pl.col("is_repair_event"))
          .then(pl.lit(None))           # C 케이스: 별도 처리
          .otherwise(pl.col("entity_pk"))
          .alias("resolved_claim_pk")
    )

    # ── Case A/B/D: claim_pk 직접 확보된 케이스 ──────────────────────────────
    df_direct = (
        df_val
        .filter(~pl.col("is_repair_event"))
        .select(["validation_type", "resolved_claim_pk"])
        .rename({"resolved_claim_pk": "claim_pk"})
        .filter(pl.col("claim_pk").is_not_null())
    )

    # ── Case C: repair_event_pk 형식 → warranty_claim 조인으로 claim_pk 확장 ──
    df_re = df_val.filter(pl.col("is_repair_event")).select(["validation_type", "entity_pk"])

    if len(df_re) > 0:
        df_re_expanded = (
            df_re
            .join(
                df_wc,
                left_on="entity_pk",
                right_on="repair_event_pk",
                how="inner",
            )
            .select(["validation_type", "claim_pk"])
        )
        df_all_flags = pl.concat([df_direct, df_re_expanded])
    else:
        df_all_flags = df_direct

    # -------------------------------------------------------------------------
    # 5. Pivot: claim_pk × validation_type → Boolean 컬럼
    # -------------------------------------------------------------------------
    df_all_flags = df_all_flags.with_columns(pl.lit(True).alias("flagged"))

    df_pivot = df_all_flags.pivot(
        index="claim_pk",
        on="validation_type",
        values="flagged",
        aggregate_function="first",
    )

    # 룰별 컬럼명 → flag_{rule} 변환 + 누락 룰은 False로 추가
    existing_cols = set(df_pivot.columns) - {"claim_pk"}
    flag_cols = []
    for rule in JLR_RULES:
        flag_col = f"flag_{rule}"
        flag_cols.append(flag_col)
        if rule in existing_cols:
            df_pivot = df_pivot.rename({rule: flag_col})
        else:
            df_pivot = df_pivot.with_columns(pl.lit(False).alias(flag_col))

    df_pivot = df_pivot.with_columns(
        [pl.col(c).fill_null(False) for c in flag_cols]
    ).select(["claim_pk"] + flag_cols)

    # -------------------------------------------------------------------------
    # 6. 원본 raw와 Left Join → flag 컬럼 null → False 처리
    # -------------------------------------------------------------------------
    df_result = df_raw.join(df_pivot, on="claim_pk", how="left").with_columns(
        [pl.col(c).fill_null(False) for c in flag_cols]
    )

    output.write_table(df_result)
