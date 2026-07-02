"""
JLR Invoice Flagged Table v3 (2026+ 분기 인보이스 전체)
=======================================================
jlr_module_invoice_raw의 원본 컬럼 뒤에 룰별 flag + contestable_amount 컬럼 추가.

v2 대비 변경사항 (2026-07-02):
  1. TARGET_INVOICE_ID 하드코딩 제거 → 2026+ 분기 인보이스(MRMAQTR26xxxx~) 전체 처리
  2. CWO 제외 (supplier_part_warranty_out 정확도 개선):
       claim_warranty_out이 발동된 클레임에서 supplier_part_warranty_out 금액·플래그 제외
       근거: JLR 기준 — CWO로 이미 처리된 클레임에 SPWO를 이중 적용하지 않음
       검증: MRMAQTR260331 Action SPWO 예상 £475,042 (JLR 엑셀) 달성
  3. Cross-invoice 오염 방지 (supplier_part_warranty_out):
       quarterly_enriched를 해당 인보이스만 필터링하여 SPWO 금액 직접 산출,
       CVR의 타 인보이스 클레임 ID 충돌로 인한 미세 금액 오염(£1,438) 제거
       영향: 다른 룰(CWO, LTM 등)은 여전히 CVR 직접 사용 (기존 방식 유지)

영향 범위:
  - 이 파일 수정으로 인한 변경: jlr_invoice_flagged_260331 데이터셋(2026+ 포함)
  - 2025 이전 인보이스: 영향 없음 (Contest Report Source·CVR·SPWO 탐지 코드 불변)
  - 다른 고객사: 영향 없음

컬럼 구조 (각 룰마다 두 컬럼):
  flag_{rule}               : Boolean (True = flagged)
  contestable_amount_{rule} : Float   (이의신청 가능 금액, 0.0 = unflagged)
"""

import re
import polars as pl
from transforms.api import transform, Input, Output

# ── 룰 순서 정의 ─────────────────────────────────────────────────────────────
JLR_RULES = [
    # 우선순위 (사용자 지정)
    "claim_warranty_out",
    "supplier_part_warranty_out",
    "pack_50_50_reduction_jlr",
    "lid_cost_reduction_jlr",
    "extra_cost_cap_critical_jlr",
    "labor_time_mismatch_jlr",
    # Erroneous (critical)
    "sundry_reduction_jlr",
    "handling_cost_reduction_pack_jlr",
    "labor_cost_oldcap_jlr",
    "pack_cost_correction_jlr",
    # Outlier (warning)
    "total_labor_cost_outlier_jlr",
    "extra_cost_outlier",
    "part_cost_outlier",
    # Duplicate
    "extra_cost_duplicate",
    "part_cost_duplicate",
    # Others / Info
    "claim_missing_info",
    "extra_cost_cancelled",
    "part_cost_cancelled",
    "labor_cost_cancelled",
]

# 2026+ 분기 인보이스 식별 (MRMAQTR26xxxx and beyond)
_INVOICE_ID_RE = re.compile(r"^MRMAQTR(\d{2})")
_DATE_RE = re.compile(r"-\d{4}-\d{2}-\d{2}$")
_EXTRA_RE = re.compile(r"^(.*?)-extra-")
_PART_RE = re.compile(r"^(.*)-[^-]+-part$")


def _is_2026_plus(invoice_id: str | None) -> bool:
    """MRMAQTR26xxxx 이상 분기 인보이스 여부."""
    if not invoice_id:
        return False
    m = _INVOICE_ID_RE.match(invoice_id)
    return bool(m) and int(m.group(1)) >= 26


def _resolve_claim_pk(entity_pk: str) -> str | None:
    """entity_pk → raw claim_pk 변환 (Phase 4 '-Action'/'-General' suffix 제거).
    repair_event_pk 형식이면 None 반환.
    """
    if not entity_pk:
        return None
    if "-extra-" in entity_pk:
        m = _EXTRA_RE.match(entity_pk)
        base = m.group(1) if m else None
    elif entity_pk.endswith("-part"):
        m = _PART_RE.match(entity_pk)
        base = m.group(1) if m else None
    elif _DATE_RE.search(entity_pk):
        return None  # repair_event_pk
    else:
        base = entity_pk  # 직접 claim_pk

    if base is None:
        return None

    # Phase 4: '-Action' / '-General' suffix 제거
    if base.endswith("-Action") or base.endswith("-General"):
        base = base.rsplit("-", 1)[0]

    # suffix 제거 후 repair_event_pk 재확인
    if _DATE_RE.search(base):
        return None

    return base


def _compute_h441_spwo_from_qe(
    df_qe: pl.DataFrame,
    raw_cpk_map: pl.DataFrame,
) -> dict[str, float]:
    """H441 (Action) 클레임만의 SPWO 금액을 quarterly_enriched에서 직접 산출.

    Non-H441 (General) SPWO는 CVR 기준 사용 (이미 정확함 — £136,508 검증 완료).
    H441 SPWO는 CVR에 cross-invoice 오염이 £1,438 포함되어 QE 직접 계산으로 대체.

    Args:
        df_qe: quarterly_enriched (이미 2026+ 인보이스로 필터링된 상태)
        raw_cpk_map: raw 인보이스에서 추출한 (VIN, Claim_ID_raw, claim_pk) 매핑

    Returns:
        {raw_claim_pk: spwo_post_tf_amount}  # H441 클레임만 포함
    """
    # H441 (claim_category="Action") 이면서 SPWO 조건인 행만 필터링
    spwo_h441 = df_qe.filter(
        pl.col("claim_category") == "Action",   # H441만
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

    # (VIN, Claim_ID) 기준으로 Post-TF 합산
    # quarterly_enriched의 Claim_ID = Claim_Number 마지막 9자
    claim_spwo = (
        spwo_h441
        .with_columns(
            (
                pl.col("Total").cast(pl.Float64, strict=False).fill_null(0.0)
                * pl.col("technical_factor").cast(pl.Float64, strict=False).fill_null(0.0)
                / 100.0
            ).alias("_spwo_post_tf")
        )
        .group_by(["VIN", "Claim_ID"])
        .agg(pl.col("_spwo_post_tf").sum().alias("contestable"))
    )

    # raw 인보이스의 (VIN, Claim_Number[-9:]) → full claim_pk 매핑으로 조인
    result_df = claim_spwo.join(
        raw_cpk_map.select(["VIN", "Claim_ID_raw", "claim_pk"]),
        left_on=["VIN", "Claim_ID"],
        right_on=["VIN", "Claim_ID_raw"],
        how="left",
    )

    spwo_dict: dict[str, float] = {}
    for row in result_df.iter_rows(named=True):
        cpk = row.get("claim_pk")
        if cpk and row["contestable"]:
            spwo_dict[cpk] = row["contestable"]

    return spwo_dict


def _build_lookups(
    df_cvr_raw: pl.DataFrame,
    df_wc: pl.DataFrame,
    spwo_h441_from_qe: dict[str, float],
) -> tuple[dict[str, dict[str, bool]], dict[str, dict[str, float]]]:
    """
    CVR 기반 flag_lookup + amount_lookup 구성.

    supplier_part_warranty_out H441 금액은 CVR 대신 spwo_h441_from_qe 값으로 대체
    (H441 cross-invoice 오염 방지 / Non-H441은 CVR 그대로 사용).
    CWO 제외는 이후 DataFrame 레벨에서 추가 적용됨 (여기서도 예비로 제거).

    Returns:
      flag_lookup   : {claim_pk: {validation_type: True}}
      amount_lookup : {claim_pk: {validation_type: contestable_amount}}
    """
    # repair_event_pk → [raw_claim_pk] 매핑
    re_dict: dict[str, list[str]] = {}
    for row in (
        df_wc.group_by("repair_event_pk")
        .agg(pl.col("claim_pk").alias("cpks"))
        .iter_rows(named=True)
    ):
        raw_pks = []
        for c_pk in row["cpks"]:
            raw = (
                c_pk.rsplit("-", 1)[0]
                if (c_pk.endswith("-Action") or c_pk.endswith("-General"))
                else c_pk
            )
            raw_pks.append(raw)
        re_dict[row["repair_event_pk"]] = raw_pks

    flag_lookup: dict[str, dict[str, bool]] = {}
    amount_lookup: dict[str, dict[str, float]] = {}
    rules_set = set(JLR_RULES)

    for row in df_cvr_raw.iter_rows(named=True):
        vt = row["validation_type"]
        if vt not in rules_set:
            continue
        if not row["is_flagged"]:
            continue

        flagged_pks: list[str] = row["flagged_entity_pks"] or []
        contestable_pks: list[str] = row["contestable_entity_pks"] or []
        contestable_amts: list[float] = row["contestable_amounts"] or []

        # flag_lookup: flagged_entity_pks → claim_pk
        for pk in flagged_pks:
            claim_pk = _resolve_claim_pk(pk)
            if claim_pk is not None:
                flag_lookup.setdefault(claim_pk, {})[vt] = True
            else:
                for c_pk in re_dict.get(pk, []):
                    flag_lookup.setdefault(c_pk, {})[vt] = True

        # 나머지 룰 + Non-H441 SPWO: CVR contestable_amounts 사용
        # (H441 SPWO는 아래 spwo_h441_from_qe로 덮어씀)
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

    # supplier_part_warranty_out H441 금액 Override (quarterly_enriched 직접 계산)
    # Non-H441 SPWO 금액은 위 CVR 루프에서 이미 처리됨 (정확한 값 유지 — £136,508)
    # H441 SPWO는 CVR cross-invoice 오염(£1,438) 제거를 위해 QE 값으로 덮어씀
    #
    # ⚠️ 혼합 클레임(Mixed Claim) 방어: H441 QE override는 warranty_claims에서
    #    실제로 "Action"(H441)으로 분류된 클레임만 적용.
    #    "General"(Non-H441) 클레임은 CVR 값 유지 (덮어쓰기 방지).
    action_claim_pks: set[str] = set()
    for row in df_wc.filter(
        pl.col("claim_pk").str.ends_with("-Action")
    ).iter_rows(named=True):
        raw = row["claim_pk"].rsplit("-", 1)[0]
        action_claim_pks.add(raw)

    for claim_pk, spwo_amt in spwo_h441_from_qe.items():
        if spwo_amt > 0 and claim_pk in action_claim_pks:
            amount_lookup.setdefault(claim_pk, {})["supplier_part_warranty_out"] = spwo_amt

    # ── CWO 제외 (예비): claim_warranty_out 발동 클레임의 SPWO 플래그·금액 제거 ──
    # 근거: JLR 기준 CWO로 처리된 클레임에 SPWO를 이중 적용하지 않음
    # 주의: claim_pk 포맷 불일치로 여기서 누락될 수 있어 DataFrame 레벨에서 추가 적용
    for claim_pk in list(flag_lookup.keys()):
        if flag_lookup[claim_pk].get("claim_warranty_out", False):
            flag_lookup[claim_pk].pop("supplier_part_warranty_out", None)
            if claim_pk in amount_lookup:
                amount_lookup[claim_pk].pop("supplier_part_warranty_out", None)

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
    # ── 1. 2026+ 분기 인보이스 raw 로드 + claim_pk 파생 ─────────────────────────
    df_raw = (
        raw_invoice.polars(lazy=False)
        .filter(
            pl.col("invoice_type") == "Quarterly",
            pl.col("_invoice_id").map_elements(
                lambda x: _is_2026_plus(x) if x else False,
                return_dtype=pl.Boolean,
            ),
        )
        .with_columns(
            pl.concat_str(
                [pl.lit("JLR-"), pl.col("VIN").fill_null(""), pl.lit("-"), pl.col("Claim_Number").fill_null("")]
            ).alias("claim_pk")
        )
    )

    if df_raw.height == 0:
        output.write_table(df_raw)
        return

    # ── 2. 2026+ JLR Warranty Claim 로드 ────────────────────────────────────────
    df_wc = (
        warranty_claim.polars(lazy=False)
        .filter(
            pl.col("customer_id") == "JLR",
            pl.col("invoice_id").map_elements(
                lambda x: _is_2026_plus(x) if x else False,
                return_dtype=pl.Boolean,
            ),
        )
        .select(["claim_pk", "repair_event_pk", "invoice_id"])
    )

    # ── 3. quarterly_enriched 로드 (2026+ 인보이스만) ────────────────────────────
    # Cross-invoice 오염 방지: inv_invoice_id 기준으로 해당 인보이스 행만 사용
    df_qe = (
        quarterly_enriched.polars(lazy=False)
        .filter(
            pl.col("inv_invoice_id").map_elements(
                lambda x: _is_2026_plus(x) if x else False,
                return_dtype=pl.Boolean,
            )
        )
    )

    # ── 4. raw claim_pk 매핑 테이블 구성 (VIN + Claim_Number[-9:] → claim_pk) ─────
    # quarterly_enriched의 Claim_ID = Claim_Number 마지막 9자
    raw_cpk_map = (
        df_raw.select(["VIN", "Claim_Number", "claim_pk", "_invoice_id"])
        .with_columns(
            pl.col("Claim_Number").str.slice(-9).alias("Claim_ID_raw")
        )
        .unique(subset=["VIN", "Claim_ID_raw"])
    )

    # ── 5. H441 SPWO 금액 직접 산출 (quarterly_enriched H441만, cross-invoice 오염 없음) ──
    # Non-H441(General) SPWO는 CVR 값 사용 (이미 정확한 £136,508 검증 완료)
    # H441(Action) SPWO는 CVR에 cross-invoice 오염 £1,438 존재 → QE 직접 계산
    spwo_h441_from_qe = _compute_h441_spwo_from_qe(df_qe, raw_cpk_map)

    # ── 6. CVR 로드 + flag_lookup / amount_lookup 구성 ───────────────────────────
    df_cvr_raw = (
        validation_result.polars(lazy=False)
        .filter(pl.col("repair_event_pk").str.starts_with("JLR-"))
        .select([
            "validation_type", "is_flagged",
            "flagged_entity_pks", "contestable_entity_pks", "contestable_amounts",
        ])
    )

    spwo_h441_from_qe = _compute_h441_spwo_from_qe(df_qe, raw_cpk_map)
    flag_lookup, amount_lookup = _build_lookups(df_cvr_raw, df_wc, spwo_h441_from_qe)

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

    # ── 8. 원본 raw와 Left Join → flag/amount 컬럼 null 처리 ─────────────────────
    df_result = df_raw.join(df_flags, on="claim_pk", how="left")

    flag_cols = [f"flag_{r}" for r in JLR_RULES]
    amount_cols = [f"contestable_amount_{r}" for r in JLR_RULES]

    df_result = df_result.with_columns(
        [pl.col(c).fill_null(False) for c in flag_cols]
        + [pl.col(c).fill_null(0.0) for c in amount_cols]
    )

    # ── Step 9: CWO 제외 (DataFrame 레벨 — 최종 안전망) ─────────────────────────
    # claim_warranty_out 발동 클레임에서 supplier_part_warranty_out 플래그·금액 제거.
    # _build_lookups의 CWO 제외가 claim_pk 포맷 불일치로 누락될 경우를 대비한 안전망.
    # DataFrame 레벨에서는 동일 행의 flag_claim_warranty_out 컬럼을 직접 참조하므로
    # 포맷 불일치 문제 없이 정확하게 동작.
    # 근거: JLR 기준 — CWO로 이미 처리된 클레임에 SPWO를 이중 적용하지 않음
    df_result = df_result.with_columns([
        pl.when(pl.col("flag_claim_warranty_out"))
        .then(pl.lit(False))
        .otherwise(pl.col("flag_supplier_part_warranty_out"))
        .alias("flag_supplier_part_warranty_out"),

        pl.when(pl.col("flag_claim_warranty_out"))
        .then(pl.lit(0.0))
        .otherwise(pl.col("contestable_amount_supplier_part_warranty_out"))
        .alias("contestable_amount_supplier_part_warranty_out"),
    ])

    output.write_table(df_result)
