"""
JLR Invoice Flagged Table v2 (Test: MRMAQTR260331)
===================================================
jlr_module_invoice_raw의 원본 컬럼 뒤에 룰별 flag + contestable_amount 컬럼 추가.

컬럼 구조 (각 룰마다 두 컬럼):
  flag_{rule}               : Boolean (True = flagged)
  contestable_amount_{rule} : Float   (CVR 기준 이의신청 가능 금액, 0.0 = unflagged)

컬럼 순서:
  [우선순위 6개]
    claim_warranty_out / supplier_part_warranty_out / pack_50_50_reduction_jlr
    lid_cost_reduction_jlr / extra_cost_cap_critical_jlr / labor_time_mismatch_jlr
  [나머지 - Erroneous → Outlier → Duplicate → Others]

entity_pk → claim_pk 변환 규칙:
  1. JLR-{VIN}-{claim_id}          → claim_pk 직접 사용
  2. JLR-{VIN}-{claim_id}-extra-{code}  → '-extra-' 이전 추출
  3. JLR-{VIN}-{claim_id}-{part_num}-part → 끝 '-{part_num}-part' 제거
  4. JLR-{VIN}-{YYYY-MM-DD} (repair_event_pk) → warranty_claim 조인으로 확장

주의: contestable_amount는 claim 단위 금액으로, 동일 claim의 여러 행에 동일값이
      반복됩니다. 합산 시에는 DISTINCT claim_pk 기준으로 처리해야 합니다.
"""

import re
import polars as pl
from transforms.api import transform, Input, Output

# ── 룰 순서 정의 ─────────────────────────────────────────────────────────────
# [우선순위 6개] + [Erroneous] + [Outlier] + [Duplicate] + [Others]
JLR_RULES = [
    # 우선순위 (사용자 지정)
    "claim_warranty_out",
    "supplier_part_warranty_out",
    "pack_50_50_reduction_jlr",          # fair usage (50/50 reduction)
    "lid_cost_reduction_jlr",
    "extra_cost_cap_critical_jlr",
    "labor_time_mismatch_jlr",
    # Erroneous (critical)
    "sundry_reduction_jlr",              # SNT Sundry Cost Reduction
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

TARGET_INVOICE_ID = "MRMAQTR260331"

_DATE_RE = re.compile(r"-\d{4}-\d{2}-\d{2}$")
_EXTRA_RE = re.compile(r"^(.*?)-extra-")
_PART_RE = re.compile(r"^(.*)-[^-]+-part$")


def _resolve_claim_pk(entity_pk: str) -> str | None:
    """entity_pk → claim_pk 변환. repair_event_pk 형식이면 None 반환.

    Phase 4 (v3.5, 2026-06-15) 이후 claim_pk에 '-Action'/'-General' suffix가 추가됨.
    jlr_module_invoice_raw는 category 정보가 없으므로 suffix를 제거하여 매칭.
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
        return None  # repair_event_pk — 별도 처리
    else:
        base = entity_pk  # 직접 claim_pk

    if base is None:
        return None

    # Phase 4: '-Action' / '-General' suffix 제거 (raw invoice에 category 정보 없음)
    if base.endswith("-Action") or base.endswith("-General"):
        base = base.rsplit("-", 1)[0]

    # suffix 제거 후 repair_event_pk 재확인 (예: JLR-VIN-DATE-Action → JLR-VIN-DATE)
    # Sundry 등 repair_event_pk 레벨 룰은 suffix 제거 후 DATE 패턴이 나타남 → re_dict 경로 사용
    if _DATE_RE.search(base):
        return None

    return base


def _build_lookups(
    df_cvr_raw: pl.DataFrame,
    df_wc: pl.DataFrame,
) -> tuple[dict[str, dict[str, bool]], dict[str, dict[str, float]]]:
    """
    Returns:
      flag_lookup   : {claim_pk: {validation_type: True}}
      amount_lookup : {claim_pk: {validation_type: contestable_amount}}
    """
    # repair_event_pk → [claim_pk] 매핑
    re_dict: dict[str, list[str]] = {}
    for row in (
        df_wc.group_by("repair_event_pk")
        .agg(pl.col("claim_pk").alias("cpks"))
        .iter_rows(named=True)
    ):
        re_dict[row["repair_event_pk"]] = row["cpks"]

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
                # repair_event_pk 케이스 → 해당 repair event의 모든 claim에 flag
                # Phase 4: WC claim_pk에 '-Action'/'-General' suffix 있음 → raw invoice와 매칭 위해 strip
                for c_pk in re_dict.get(pk, []):
                    raw_cpk = c_pk.rsplit("-", 1)[0] if (c_pk.endswith("-Action") or c_pk.endswith("-General")) else c_pk
                    flag_lookup.setdefault(raw_cpk, {})[vt] = True

        # amount_lookup: contestable_entity_pks + contestable_amounts 병렬 처리
        for pk, amt in zip(contestable_pks, contestable_amts):
            if amt is None:
                continue
            claim_pk = _resolve_claim_pk(pk)
            if claim_pk is not None:
                prev = amount_lookup.get(claim_pk, {}).get(vt, 0.0)
                amount_lookup.setdefault(claim_pk, {})[vt] = prev + amt
            else:
                # repair_event_pk 케이스 → 금액은 각 claim에 동일하게 할당
                # Phase 4: WC claim_pk suffix strip
                for c_pk in re_dict.get(pk, []):
                    raw_cpk = c_pk.rsplit("-", 1)[0] if (c_pk.endswith("-Action") or c_pk.endswith("-General")) else c_pk
                    prev = amount_lookup.get(raw_cpk, {}).get(vt, 0.0)
                    amount_lookup.setdefault(raw_cpk, {})[vt] = prev + amt

    return flag_lookup, amount_lookup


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
    # 2. JLR Warranty Claim (repair_event_pk 확장용 + MRMAQTR260331 필터)
    # -------------------------------------------------------------------------
    df_wc = (
        warranty_claim.polars(lazy=False)
        .filter(pl.col("invoice_id") == TARGET_INVOICE_ID)
        .select(["claim_pk", "repair_event_pk"])
    )

    # -------------------------------------------------------------------------
    # 3. Claim Validation Result → flag_lookup + amount_lookup 구성
    # -------------------------------------------------------------------------
    df_cvr_raw = (
        validation_result.polars(lazy=False)
        .filter(pl.col("repair_event_pk").str.starts_with("JLR-"))
        .select([
            "validation_type", "is_flagged",
            "flagged_entity_pks", "contestable_entity_pks", "contestable_amounts",
        ])
    )

    flag_lookup, amount_lookup = _build_lookups(df_cvr_raw, df_wc)

    # -------------------------------------------------------------------------
    # 4. claim_pk별 flag/amount Polars DataFrame 생성
    # -------------------------------------------------------------------------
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

    # 컬럼 스키마 정의
    schema: dict[str, pl.PolarsDataType] = {"claim_pk": pl.String}
    for rule in JLR_RULES:
        schema[f"flag_{rule}"] = pl.Boolean
        schema[f"contestable_amount_{rule}"] = pl.Float64

    if rows:
        df_flags = pl.DataFrame(rows, schema=schema)
    else:
        df_flags = pl.DataFrame(schema=schema)

    # -------------------------------------------------------------------------
    # 5. 원본 raw와 Left Join → flag/amount 컬럼 null 처리
    # -------------------------------------------------------------------------
    df_result = df_raw.join(df_flags, on="claim_pk", how="left")

    flag_cols = [f"flag_{r}" for r in JLR_RULES]
    amount_cols = [f"contestable_amount_{r}" for r in JLR_RULES]

    df_result = df_result.with_columns(
        [pl.col(c).fill_null(False) for c in flag_cols]
        + [pl.col(c).fill_null(0.0) for c in amount_cols]
    )

    output.write_table(df_result)
