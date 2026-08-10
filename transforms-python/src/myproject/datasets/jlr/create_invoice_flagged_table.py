"""
JLR Invoice Flagged Table v4 (2026+ 분기 인보이스 전체)
=======================================================
jlr_module_invoice_raw의 원본 컬럼 뒤에 룰별 flag + contestable_amount 컬럼 추가.

v4 변경사항 (2026-07-02):
  1. TARGET_INVOICE_ID 하드코딩 제거 → 2026+ 분기 인보이스(MRMAQTR26xxxx~) 전체 처리
  2. CWO 제외: claim_warranty_out 발동 클레임에서 SPWO 플래그·금액 제거 (Step 9)
  3. SPWO H441/Non-H441 행 레벨 분리 (Step 10) — v4 핵심:
       문제: CVR이 동일 claim_pk의 H441+Non-H441 금액을 합산 → Non-H441 행에도 H441 금액 포함
       해결: SPWO 금액을 amount_lookup에서 제거, 각 행의 H441_Decision에 따라 행 레벨 적용
         - H441 행   → QE 직접 계산 금액 (cross-invoice 오염 제거, £475,042)
         - Non-H441 행 → CVR '-General' entity_pk 금액만 (정확한 £136,508)
  4. quarterly_enriched 입력: H441 SPWO cross-invoice 오염 방지용

v4.1 변경사항 (2026-07-07):
  5. Lid/LTM/Fair Usage Phase 4 행 레벨 분리:
       문제: _build_lookups에서 동일 claim_pk의 Action+General 금액 합산 →
             Non-H441 행에 Action 금액이 과대 적용됨
       해결: lid_cost_reduction_jlr, labor_time_mismatch_jlr, fair_usage_reduction_jlr도
             SPWO와 동일한 방식으로 amount_lookup에서 제외 후 Step 10에서 행 레벨 적용
         - H441 행   → CVR '-Action' entity_pk 금액
         - Non-H441 행 → CVR '-General' entity_pk 금액
         - Fair Usage: CVR에 '-Action'만 존재 → Non-H441 = £0 (JLR 기준과 일치)

영향 범위:
  - jlr_invoice_flagged_260331 데이터셋 (2026+ 전체) 만 영향
  - 2025 이전 인보이스·CVR·REVS: 불변
  - 다른 고객사: 영향 없음
"""

import re
import polars as pl
from transforms.api import transform, Input, Output

# ── 룰 순서 정의 ─────────────────────────────────────────────────────────────
JLR_RULES = [
    "claim_warranty_out",
    "supplier_part_warranty_out",
    "fair_usage_reduction_jlr",        # 2026+ Quarterly 전용 (이전: pack_50_50_reduction_jlr 오매핑)
    "pack_50_50_reduction_jlr",        # Pack 인보이스 전용
    "lid_cost_reduction_jlr",
    "extra_cost_cap_critical_jlr",
    "labor_time_mismatch_jlr",
    "sundry_reduction_jlr",
    "handling_cost_reduction_pack_jlr",
    "labor_cost_oldcap_jlr",
    "pack_cost_correction_jlr",
    "total_labor_cost_outlier_jlr",
    "extra_cost_outlier",
    "part_cost_outlier",
    "extra_cost_duplicate",
    "part_cost_duplicate",
    "claim_missing_info",
    "extra_cost_cancelled",
    "part_cost_cancelled",
    "labor_cost_cancelled",
]

_INVOICE_ID_RE = re.compile(r"^MRMAQTR(\d{2})")
_DATE_RE = re.compile(r"-\d{4}-\d{2}-\d{2}$")
_EXTRA_RE = re.compile(r"^(.*?)-extra-")
_PART_RE = re.compile(r"^(.*)-[^-]+-part$")
# labor_time_mismatch_jlr / labor_cost_oldcap_jlr item-level entity_pk 대응 (rank-walk
# 부분 개선, 2026-07-29): entity_pk가 claim_pk 직접이 아니라 claim_labor_item_pk
# ({claim_pk}-labor_module / -labor_part / -labor_pack, create_claim_labor_item_table.py
# 참고)로 바뀌었으므로, claim_pk를 복원하려면 이 suffix를 먼저 제거해야 함.
_LABOR_ITEM_RE = re.compile(r"^(.*)-labor_(?:module|part|pack)$")


def _is_2026_plus(invoice_id: str | None) -> bool:
    if not invoice_id:
        return False
    m = _INVOICE_ID_RE.match(invoice_id)
    return bool(m) and int(m.group(1)) >= 26


def _resolve_claim_pk(entity_pk: str) -> str | None:
    if not entity_pk:
        return None
    if "-extra-" in entity_pk:
        m = _EXTRA_RE.match(entity_pk)
        base = m.group(1) if m else None
    elif entity_pk.endswith("-part"):
        m = _PART_RE.match(entity_pk)
        base = m.group(1) if m else None
    elif _LABOR_ITEM_RE.search(entity_pk):
        m = _LABOR_ITEM_RE.match(entity_pk)
        base = m.group(1) if m else None
    elif _DATE_RE.search(entity_pk):
        return None
    else:
        base = entity_pk

    if base is None:
        return None

    if base.endswith("-Action") or base.endswith("-General"):
        base = base.rsplit("-", 1)[0]

    if _DATE_RE.search(base):
        return None

    return base


def _compute_h441_spwo_from_qe(
    df_qe: pl.DataFrame,
    raw_cpk_map: pl.DataFrame,
) -> dict[str, float]:
    """H441(Action) 클레임의 SPWO 금액을 quarterly_enriched에서 직접 계산.
    CVR cross-invoice 오염(£1,438) 제거 목적.
    Returns: {raw_claim_pk: spwo_post_tf}
    """
    spwo_h441 = df_qe.filter(
        pl.col("claim_category") == "Action",
        pl.col("out_of_warranty").is_not_null(),
        pl.col("out_of_warranty").str.to_lowercase().is_in(["yes", "out of warranty"]),
        pl.col("yazaki_or_mqw").is_not_null(),
        (
            pl.col("yazaki_or_mqw").str.to_lowercase().str.contains("yazaki")
            | pl.col("yazaki_or_mqw").str.to_lowercase().str.contains("mqt")
            | pl.col("yazaki_or_mqw").str.to_lowercase().str.contains("mqw")
        ),
    )

    if spwo_h441.height == 0:
        return {}

    claim_spwo = (
        spwo_h441
        .with_columns(
            (pl.col("Total").cast(pl.Float64, strict=False).fill_null(0.0)
             * pl.col("technical_factor").cast(pl.Float64, strict=False).fill_null(0.0)
             / 100.0).alias("_spwo_post_tf")
        )
        .group_by(["VIN", "Claim_ID"])
        .agg(pl.col("_spwo_post_tf").sum().alias("contestable"))
    )

    result_df = claim_spwo.join(
        raw_cpk_map.select(["VIN", "Claim_ID_raw", "claim_pk"]),
        left_on=["VIN", "Claim_ID"],
        right_on=["VIN", "Claim_ID_raw"],
        how="left",
    )

    return {
        row["claim_pk"]: row["contestable"]
        for row in result_df.iter_rows(named=True)
        if row.get("claim_pk") and row.get("contestable")
    }


def _compute_non_h441_spwo_from_cvr(df_cvr_raw: pl.DataFrame) -> dict[str, float]:
    """CVR에서 Non-H441('-General' 포함) SPWO 금액만 추출.
    H441(Action) 금액은 제외: 혼합 클레임에서 H441+Non-H441 합산 방지.

    v3.1 (2026-08-08): SPWO가 item-level로 전환되며 entity_pk가
    "...-General-{Part_Code}-part[-{seq}]" 형태가 되어 더는 "-General"로 끝나지
    않는다. pk.endswith("-General")는 이제 SPWO에서 항상 False가 되어 Non-H441
    SPWO 금액이 전부 누락되는 버그가 있었음 — 다른 함수들(_compute_action_amounts_from_cvr,
    _compute_general_amounts_from_cvr)과 동일하게 "in" 서브스트링 체크로 통일하여 수정.
    Returns: {raw_claim_pk: spwo_post_tf}
    """
    non_h441_spwo: dict[str, float] = {}
    spwo_rows = df_cvr_raw.filter(
        (pl.col("validation_type") == "supplier_part_warranty_out") & pl.col("is_flagged")
    )
    for row in spwo_rows.iter_rows(named=True):
        for pk, amt in zip(row["contestable_entity_pks"] or [], row["contestable_amounts"] or []):
            if isinstance(pk, str) and "-General" in pk and amt:
                claim_pk = _resolve_claim_pk(pk)
                if claim_pk:
                    non_h441_spwo[claim_pk] = non_h441_spwo.get(claim_pk, 0.0) + amt
    return non_h441_spwo


def _compute_action_amounts_from_cvr(
    df_cvr_raw: pl.DataFrame,
    validation_type: str,
) -> dict[str, float]:
    """CVR에서 '-Action' entity_pk의 해당 룰 금액만 추출.

    Lid(lid_cost_reduction_jlr), LTM(labor_time_mismatch_jlr) 행 레벨 분리에 사용.
    - Lid entity_pk 예시: JLR-VIN-Claim-Action-Part-part
    - LTM entity_pk 예시: JLR-VIN-Claim-Action

    H441(Action) 행에만 이 금액을 적용하도록 Step 10에서 사용.
    Returns: {raw_claim_pk: contestable_amount}
    """
    action_amounts: dict[str, float] = {}
    rows = df_cvr_raw.filter(
        (pl.col("validation_type") == validation_type) & pl.col("is_flagged")
    )
    for row in rows.iter_rows(named=True):
        for pk, amt in zip(row["contestable_entity_pks"] or [], row["contestable_amounts"] or []):
            if isinstance(pk, str) and "-Action" in pk and amt:
                claim_pk = _resolve_claim_pk(pk)
                if claim_pk:
                    action_amounts[claim_pk] = action_amounts.get(claim_pk, 0.0) + amt
    return action_amounts


def _compute_general_amounts_from_cvr(
    df_cvr_raw: pl.DataFrame,
    validation_type: str,
) -> dict[str, float]:
    """CVR에서 '-General' entity_pk의 해당 룰 금액만 추출.

    Lid(lid_cost_reduction_jlr), LTM(labor_time_mismatch_jlr) 행 레벨 분리에 사용.
    - Lid entity_pk 예시: JLR-VIN-Claim-General-Part-part
    - LTM entity_pk 예시: JLR-VIN-Claim-General

    Non-H441(General) 행에만 이 금액을 적용하도록 Step 10에서 사용.
    Returns: {raw_claim_pk: contestable_amount}
    """
    general_amounts: dict[str, float] = {}
    rows = df_cvr_raw.filter(
        (pl.col("validation_type") == validation_type) & pl.col("is_flagged")
    )
    for row in rows.iter_rows(named=True):
        for pk, amt in zip(row["contestable_entity_pks"] or [], row["contestable_amounts"] or []):
            if isinstance(pk, str) and "-General" in pk and amt:
                claim_pk = _resolve_claim_pk(pk)
                if claim_pk:
                    general_amounts[claim_pk] = general_amounts.get(claim_pk, 0.0) + amt
    return general_amounts


def _build_lookups(
    df_cvr_raw: pl.DataFrame,
    df_wc: pl.DataFrame,
) -> tuple[dict[str, dict[str, bool]], dict[str, dict[str, float]]]:
    """CVR 기반 flag_lookup + amount_lookup 구성.

    SPWO(supplier_part_warranty_out) 금액은 amount_lookup에 포함하지 않음.
    → H441/Non-H441 금액은 Step 10에서 행 레벨로 적용.
    SPWO flag는 CVR 기준으로 정상 설정.
    """
    re_dict: dict[str, list[str]] = {}
    for row in (
        df_wc.group_by("repair_event_pk")
        .agg(pl.col("claim_pk").alias("cpks"))
        .iter_rows(named=True)
    ):
        raw_pks = [
            c_pk.rsplit("-", 1)[0] if (c_pk.endswith("-Action") or c_pk.endswith("-General")) else c_pk
            for c_pk in row["cpks"]
        ]
        re_dict[row["repair_event_pk"]] = raw_pks

    flag_lookup: dict[str, dict[str, bool]] = {}
    amount_lookup: dict[str, dict[str, float]] = {}
    rules_set = set(JLR_RULES)

    for row in df_cvr_raw.iter_rows(named=True):
        vt = row["validation_type"]
        if vt not in rules_set or not row["is_flagged"]:
            continue

        flagged_pks: list[str] = row["flagged_entity_pks"] or []
        contestable_pks: list[str] = row["contestable_entity_pks"] or []
        contestable_amts: list[float] = row["contestable_amounts"] or []

        # flag_lookup: 모든 룰의 플래그 설정 (SPWO 포함)
        for pk in flagged_pks:
            claim_pk = _resolve_claim_pk(pk)
            if claim_pk is not None:
                flag_lookup.setdefault(claim_pk, {})[vt] = True
            else:
                for c_pk in re_dict.get(pk, []):
                    flag_lookup.setdefault(c_pk, {})[vt] = True

        # amount_lookup: SPWO·Fair Usage·Lid·LTM는 Step 10에서 H441/Non-H441 행 레벨로 적용하므로 여기서 제외
        # fair_usage_reduction_jlr: CVR entity_pk에 '-Action'만 존재 (General 없음)
        # → H441 행에만 Action 금액 적용, Non-H441 행 = £0 (JLR General Fair Usage = £0)
        if vt in ("supplier_part_warranty_out", "fair_usage_reduction_jlr", "lid_cost_reduction_jlr", "labor_time_mismatch_jlr"):
            continue

        # 나머지 룰: CVR contestable_amounts 사용
        for pk, amt in zip(contestable_pks, contestable_amts):
            if amt is None:
                continue
            claim_pk = _resolve_claim_pk(pk)
            if claim_pk is not None:
                prev = amount_lookup.get(claim_pk, {}).get(vt, 0.0)
                amount_lookup.setdefault(claim_pk, {})[vt] = prev + amt
            else:
                for c_pk in re_dict.get(pk, []):
                    prev = amount_lookup.get(c_pk, {}).get(vt, 0.0)
                    amount_lookup.setdefault(c_pk, {})[vt] = prev + amt

    # CWO 제외 (예비): claim_warranty_out 발동 클레임의 SPWO 플래그 제거
    for claim_pk in list(flag_lookup.keys()):
        if flag_lookup[claim_pk].get("claim_warranty_out", False):
            flag_lookup[claim_pk].pop("supplier_part_warranty_out", None)

    return flag_lookup, amount_lookup


@transform.using(
    raw_invoice=Input("ri.foundry.main.dataset.82b4730d-1ca9-434a-8609-078225bc086e"),
    validation_result=Input("ri.foundry.main.dataset.f6343fe3-21bd-4cd6-adc2-5542fbd40176"),
    warranty_claim=Input("ri.foundry.main.dataset.b6938b84-01bb-4e32-a575-94cae12f777e"),
    quarterly_enriched=Input("ri.foundry.main.dataset.01a8ad36-b5e5-4722-a80e-79f5757efd96"),
    output=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing"
        "/Datasets/Customers/JLR/1-1) Invoice Parser/(X) test"
        "/jlr_invoice_flagged_260331"
    ),
)
def compute(raw_invoice, validation_result, warranty_claim, quarterly_enriched, output):
    # ── 1. 2026+ 분기 인보이스 raw 로드 ─────────────────────────────────────────
    # v4.2 (2026-07-13): Claim_Number normalization fix - use last 9 chars only
    df_raw = (
        raw_invoice.polars(lazy=False)
        .filter(
            pl.col("invoice_type") == "Quarterly",
            pl.col("_invoice_id").map_elements(lambda x: _is_2026_plus(x) if x else False, return_dtype=pl.Boolean),
        )
        .with_columns(
            pl.concat_str([
                pl.lit("JLR-"),
                pl.col("VIN").fill_null(""),
                pl.lit("-"),
                pl.col("Claim_Number").fill_null("").str.slice(-9),
            ]).alias("claim_pk")
        )
    )

    if df_raw.height == 0:
        output.write_table(df_raw)
        return

    # ── 2. 2026+ JLR Warranty Claim ─────────────────────────────────────────────
    df_wc = (
        warranty_claim.polars(lazy=False)
        .filter(
            pl.col("customer_id") == "JLR",
            pl.col("invoice_id").map_elements(lambda x: _is_2026_plus(x) if x else False, return_dtype=pl.Boolean),
        )
        .select(["claim_pk", "repair_event_pk", "invoice_id"])
    )

    # ── 3. quarterly_enriched (2026+ only) ──────────────────────────────────────
    df_qe = (
        quarterly_enriched.polars(lazy=False)
        .filter(pl.col("inv_invoice_id").map_elements(lambda x: _is_2026_plus(x) if x else False, return_dtype=pl.Boolean))
    )

    # ── 4. raw claim_pk 매핑 ────────────────────────────────────────────────────
    raw_cpk_map = (
        df_raw.select(["VIN", "Claim_Number", "claim_pk", "_invoice_id"])
        .with_columns(pl.col("Claim_Number").str.slice(-9).alias("Claim_ID_raw"))
        .unique(subset=["VIN", "Claim_ID_raw"])
    )

    # ── 5. SPWO 금액 준비 ────────────────────────────────────────────────────────
    # H441: QE 직접 계산 (cross-invoice 오염 제거)
    # Non-H441: CVR '-General' entity_pk만 사용 (혼합 클레임 H441 금액 배제)
    spwo_h441_from_qe = _compute_h441_spwo_from_qe(df_qe, raw_cpk_map)

    # ── 6. CVR 로드 ─────────────────────────────────────────────────────────────
    df_cvr_raw = (
        validation_result.polars(lazy=False)
        .filter(pl.col("repair_event_pk").str.starts_with("JLR-"))
        .select(["validation_type", "is_flagged", "flagged_entity_pks", "contestable_entity_pks", "contestable_amounts"])
    )

    non_h441_spwo = _compute_non_h441_spwo_from_cvr(df_cvr_raw)
    action_fair_usage = _compute_action_amounts_from_cvr(df_cvr_raw, "fair_usage_reduction_jlr")
    general_fair_usage = _compute_general_amounts_from_cvr(df_cvr_raw, "fair_usage_reduction_jlr")
    action_lid = _compute_action_amounts_from_cvr(df_cvr_raw, "lid_cost_reduction_jlr")
    general_lid = _compute_general_amounts_from_cvr(df_cvr_raw, "lid_cost_reduction_jlr")
    action_ltm = _compute_action_amounts_from_cvr(df_cvr_raw, "labor_time_mismatch_jlr")
    general_ltm = _compute_general_amounts_from_cvr(df_cvr_raw, "labor_time_mismatch_jlr")
    flag_lookup, amount_lookup = _build_lookups(df_cvr_raw, df_wc)

    # ── 7. claim_pk별 flag/amount DataFrame 생성 ─────────────────────────────────
    all_claim_pks = set(flag_lookup.keys()) | set(amount_lookup.keys())

    rows = []
    for c_pk in all_claim_pks:
        row: dict = {"claim_pk": c_pk}
        flags = flag_lookup.get(c_pk, {})
        amounts = amount_lookup.get(c_pk, {})
        for rule in JLR_RULES:
            row[f"flag_{rule}"] = flags.get(rule, False)
            row[f"contestable_amount_{rule}"] = amounts.get(rule, 0.0)
        rows.append(row)

    schema: dict[str, pl.PolarsDataType] = {"claim_pk": pl.String}
    for rule in JLR_RULES:
        schema[f"flag_{rule}"] = pl.Boolean
        schema[f"contestable_amount_{rule}"] = pl.Float64

    df_flags = pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)

    # ── 8. 원본 raw와 Left Join ──────────────────────────────────────────────────
    df_result = df_raw.join(df_flags, on="claim_pk", how="left")

    flag_cols = [f"flag_{r}" for r in JLR_RULES]
    amount_cols = [f"contestable_amount_{r}" for r in JLR_RULES]

    df_result = df_result.with_columns(
        [pl.col(c).fill_null(False) for c in flag_cols]
        + [pl.col(c).fill_null(0.0) for c in amount_cols]
    )

    # ── Step 9: CWO 제외 (DataFrame 레벨) — 모든 non-terminal 룰에 적용 ──────────
    # JLR 기준: claim_warranty_out(terminal)이 발동된 클레임에서
    # 모든 다른 룰의 플래그·금액 제거 (MECE terminal 로직 일관성 유지)
    # 대상: SPWO, Fair Usage, Lid, LTM, ExtraCap, Sundry 등 claim_warranty_out 제외 전체
    # ※ SPWO는 Step 10에서 행 레벨 H441/Non-H441 분리 적용
    _NON_TERMINAL_RULES = [r for r in JLR_RULES if r != "claim_warranty_out"]
    _cwo_exclusion = []
    for _rule in _NON_TERMINAL_RULES:
        _cwo_exclusion.extend([
            pl.when(pl.col("flag_claim_warranty_out"))
            .then(pl.lit(False))
            .otherwise(pl.col(f"flag_{_rule}"))
            .alias(f"flag_{_rule}"),
            pl.when(pl.col("flag_claim_warranty_out"))
            .then(pl.lit(0.0))
            .otherwise(pl.col(f"contestable_amount_{_rule}"))
            .alias(f"contestable_amount_{_rule}"),
        ])
    df_result = df_result.with_columns(_cwo_exclusion)

    # ── Step 10: SPWO / Lid / LTM / Fair Usage 금액 행 레벨 적용 ───────────────
    # 공통 원칙: H441 행 → Action CVR 금액, Non-H441 행 → General CVR 금액
    #
    # SPWO:
    #   H441   → QE 직접 계산 금액 (cross-invoice 오염 제거, £475,042)
    #   Non-H441 → CVR '-General' 금액만 (정확한 £136,508)
    #
    # Lid / LTM:
    #   H441   → CVR '-Action' entity_pk 금액
    #   Non-H441 → CVR '-General' entity_pk 금액
    #   근거: CVR entity_pk에 '-Action'/'-General' suffix가 명시되어 있으며,
    #         동일 claim_pk에 Action+General을 합산하면 Non-H441 행이 과대계상됨
    #
    # Fair Usage:
    #   H441   → CVR '-Action' entity_pk 금액
    #   Non-H441 → £0 (CVR에 '-General' entity_pk 없음, JLR General Fair Usage = £0)

    # SPWO lookup DataFrames
    h441_df = pl.DataFrame(
        {"claim_pk": list(spwo_h441_from_qe.keys()), "_h441_spwo": list(spwo_h441_from_qe.values())},
        schema={"claim_pk": pl.String, "_h441_spwo": pl.Float64},
    )
    non_h441_df = pl.DataFrame(
        {"claim_pk": list(non_h441_spwo.keys()), "_non_h441_spwo": list(non_h441_spwo.values())},
        schema={"claim_pk": pl.String, "_non_h441_spwo": pl.Float64},
    )

    # Fair Usage lookup DataFrame (Action only — CVR에 General entity_pk 없음)
    action_fair_usage_df = pl.DataFrame(
        {"claim_pk": list(action_fair_usage.keys()), "_action_fair_usage": list(action_fair_usage.values())},
        schema={"claim_pk": pl.String, "_action_fair_usage": pl.Float64},
    )
    general_fair_usage_df = pl.DataFrame(
        {"claim_pk": list(general_fair_usage.keys()), "_general_fair_usage": list(general_fair_usage.values())},
        schema={"claim_pk": pl.String, "_general_fair_usage": pl.Float64},
    )

    # Lid lookup DataFrames
    action_lid_df = pl.DataFrame(
        {"claim_pk": list(action_lid.keys()), "_action_lid": list(action_lid.values())},
        schema={"claim_pk": pl.String, "_action_lid": pl.Float64},
    )
    general_lid_df = pl.DataFrame(
        {"claim_pk": list(general_lid.keys()), "_general_lid": list(general_lid.values())},
        schema={"claim_pk": pl.String, "_general_lid": pl.Float64},
    )

    # LTM lookup DataFrames
    action_ltm_df = pl.DataFrame(
        {"claim_pk": list(action_ltm.keys()), "_action_ltm": list(action_ltm.values())},
        schema={"claim_pk": pl.String, "_action_ltm": pl.Float64},
    )
    general_ltm_df = pl.DataFrame(
        {"claim_pk": list(general_ltm.keys()), "_general_ltm": list(general_ltm.values())},
        schema={"claim_pk": pl.String, "_general_ltm": pl.Float64},
    )

    df_result = (
        df_result
        .join(h441_df, on="claim_pk", how="left")
        .join(non_h441_df, on="claim_pk", how="left")
        .join(action_fair_usage_df, on="claim_pk", how="left")
        .join(general_fair_usage_df, on="claim_pk", how="left")
        .join(action_lid_df, on="claim_pk", how="left")
        .join(general_lid_df, on="claim_pk", how="left")
        .join(action_ltm_df, on="claim_pk", how="left")
        .join(general_ltm_df, on="claim_pk", how="left")
    )

    df_result = df_result.with_columns([
        # Fair Usage: H441 → CVR Action, Non-H441 → CVR General
        # v6: detect_fair_usage_reduction_jlr.py가 General(Non-H441) claim_category도 처리하도록
        #     수정되어 CVR에 '-General' entity_pk가 생성됨 → Lid/LTM과 동일하게 행 레벨 적용
        pl.when(
            pl.col("flag_fair_usage_reduction_jlr") & (pl.col("H441_Decision") != "Non-H441")
        ).then(pl.col("_action_fair_usage").fill_null(0.0))
        .when(
            pl.col("flag_fair_usage_reduction_jlr") & (pl.col("H441_Decision") == "Non-H441")
        ).then(pl.col("_general_fair_usage").fill_null(0.0))
        .otherwise(pl.lit(0.0))
        .alias("contestable_amount_fair_usage_reduction_jlr"),

        # SPWO: H441 → QE 계산, Non-H441 → CVR General
        pl.when(
            pl.col("flag_supplier_part_warranty_out") & (pl.col("H441_Decision") != "Non-H441")
        ).then(pl.col("_h441_spwo").fill_null(0.0))
        .when(
            pl.col("flag_supplier_part_warranty_out") & (pl.col("H441_Decision") == "Non-H441")
        ).then(pl.col("_non_h441_spwo").fill_null(0.0))
        .otherwise(pl.lit(0.0))
        .alias("contestable_amount_supplier_part_warranty_out"),

        # Lid: H441 → CVR Action, Non-H441 → CVR General
        pl.when(
            pl.col("flag_lid_cost_reduction_jlr") & (pl.col("H441_Decision") != "Non-H441")
        ).then(pl.col("_action_lid").fill_null(0.0))
        .when(
            pl.col("flag_lid_cost_reduction_jlr") & (pl.col("H441_Decision") == "Non-H441")
        ).then(pl.col("_general_lid").fill_null(0.0))
        .otherwise(pl.lit(0.0))
        .alias("contestable_amount_lid_cost_reduction_jlr"),

        # LTM: H441 → CVR Action, Non-H441 → CVR General
        pl.when(
            pl.col("flag_labor_time_mismatch_jlr") & (pl.col("H441_Decision") != "Non-H441")
        ).then(pl.col("_action_ltm").fill_null(0.0))
        .when(
            pl.col("flag_labor_time_mismatch_jlr") & (pl.col("H441_Decision") == "Non-H441")
        ).then(pl.col("_general_ltm").fill_null(0.0))
        .otherwise(pl.lit(0.0))
        .alias("contestable_amount_labor_time_mismatch_jlr"),
    ]).drop(["_h441_spwo", "_non_h441_spwo", "_action_fair_usage", "_general_fair_usage", "_action_lid", "_general_lid", "_action_ltm", "_general_ltm"])

    output.write_table(df_result)
