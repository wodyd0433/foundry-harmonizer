"""
Audi Field General Warranty Claim — Harmonizer
================================================
Creates WarrantyClaim schema from Excel HR + Labor/Part/Extra Item tables.

Inputs:
  1. Excel Harmonize Ready     — base claim info (6,580 rows)
  2. AUDI FG Claim Labor Item  — labor cost aggregation
  3. AUDI FG Claim Part Item   — part cost aggregation
  4. AUDI FG Claim Extra Item  — extra-only claims (85 rows, separate concat)

Output: AUDI FG Warranty Claim (40 cols, ~6,665 rows)

Architecture:
  - Base claims (6,580): from Excel HR + Labor/Part cost JOIN
  - Extra claims (85): from Extra Item (invoice-level, NoVIN, HKMC pattern)
  - CONCAT → final output

repair_event_pk:
  - Audi-specific: 7-day OR 15km tolerance (aligned with Claim Validation grouping)
  - Same group if date_diff ≤ 7 OR mileage_diff ≤ 15km
  - VIN NULL claims: one surrogate event per claim using claim_pk + "-RE"
"""

from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...common.technical_factor import (
    LINE_TF_MAX,
    LINE_TF_MIN,
    item_tf_bounds,
    uniform_or_effective_tf_expr,
)
from ...schemas.warranty_claim import WarrantyClaim
from ...schemas.customer import Customer
from ..shared import repair_shop_id_expr, repair_shop_pk_expr


# ═══════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════
REPAIR_EVENT_DATE_TOLERANCE_DAYS = 7   # Audi-specific (aligned with Claim Validation grouping)
REPAIR_EVENT_MILEAGE_TOLERANCE = 15    # km (aligned with Claim Validation grouping)

# claim_id = Audi가 부여한 claim 번호. 딜러(Haendler_Nr)가 낸 보증 신청(Antrags_Nr)이
# 한 claim이므로 "{haendler_nr}-{antrags_nr}"로 만든다. 같은 claim이 다른 invoice에
# 재청구되면 같은 claim_id가 되어 재청구가 드러난다.
CLAIM_ID_SEPARATOR = "-"
# 옛 형식 신청 번호는 "79350     01"처럼 번호와 순번 사이에 공백이 여러 칸이다.
CLAIM_ID_WHITESPACE_PATTERN = r"\s+"
# freight(EXTRA)는 invoice 단위 비용이라 신청 번호가 없다. b_nr은 final 전에도 있어
# invoice 번호와 달리 값이 바뀌지 않는다.
FREIGHT_CLAIM_ID_PREFIX = "FREIGHT-"
EXTRA_CLAIM_PK_B_NR_PATTERN = r"-NoVIN-(B\d+)-"
# 원천에 VIN이 없는 차량 claim의 임시 VIN. 실제 VIN이 아니다.
# QMS가 VIN 17자리를 필수로 받고, QMS 등록 이력도 같은 값을 썼다 (예: invoice 2000371938).
NO_VIN_VEHICLE_PLACEHOLDER = "W0000000000000000"


# ═══════════════════════════════════════════════════════════════════════
# Helper: Date + Mileage OR-based repair event grouping (GSW benchmark)
# ═══════════════════════════════════════════════════════════════════════
def _assign_repair_event_pk(
    df: pl.DataFrame, customer_id: str, date_tolerance_days: int, mileage_tolerance: int,
) -> pl.DataFrame:
    """
    Assign repair_event_pk using date+mileage OR-based greedy grouping.

    GSW benchmark: claims stay in the same group if EITHER date OR mileage
    is within tolerance (OR logic for grouping, AND logic for splitting).

    Logic:
      - Sort by (vin, repair_date, mileage)
      - Same group: date_diff ≤ 7 OR mileage_diff ≤ 15  (either within tolerance)
      - New group:  date_diff > 7 AND mileage_diff > 15  (both exceed tolerance)
      - PK = "AUDI-{vin}-{min_repair_date_in_group}-{group_idx}"

    Note: ~1% of claim pairs are affected by OR vs AND logic difference.
    Stale data risk (6.6% of VIN pairs with identical km across 4-5 year gaps)
    exists but is accepted for consistency with GSW benchmark approach.
    """
    # Keep the existing VIN/date grouping path unchanged.
    has_vin = df.filter(
        pl.col(WarrantyClaim.vin).is_not_null()
        & pl.col(WarrantyClaim.repair_date).is_not_null()
    )

    # VIN NULL claims cannot participate in VIN-based grouping.
    # Assign one deterministic surrogate repair event per claim.
    no_vin = df.filter(
        pl.col(WarrantyClaim.vin).is_null()
    ).with_columns(
        (
            pl.col(WarrantyClaim.claim_pk)
            + pl.lit("-RE")
        ).alias(WarrantyClaim.repair_event_pk)
    )

    # A present VIN with a missing repair date is not a NoVIN claim and
    # therefore keeps the existing NULL repair_event_pk behavior.
    missing_repair_date = df.filter(
        pl.col(WarrantyClaim.vin).is_not_null()
        & pl.col(WarrantyClaim.repair_date).is_null()
    ).with_columns(
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.repair_event_pk)
    )

    ungroupable = pl.concat([no_vin, missing_repair_date], how="diagonal")

    if has_vin.height == 0:
        return ungroupable

    # Sort by VIN + repair_date + mileage
    sorted_df = has_vin.sort([WarrantyClaim.vin, WarrantyClaim.repair_date, WarrantyClaim.mileage])

    # Compute diffs to previous row within each VIN
    sorted_df = sorted_df.with_columns(
        pl.col(WarrantyClaim.repair_date)
        .diff()
        .over(WarrantyClaim.vin)
        .dt.total_days()
        .alias("_date_diff"),
        pl.col(WarrantyClaim.mileage)
        .diff()
        .over(WarrantyClaim.vin)
        .alias("_mileage_diff"),
    )

    # New group: first row OR (date > tolerance AND mileage > tolerance)
    # i.e., same group if EITHER date OR mileage is within tolerance
    sorted_df = sorted_df.with_columns(
        (
            pl.col("_date_diff").is_null()
            | (
                (pl.col("_date_diff").abs() > date_tolerance_days)
                & (pl.col("_mileage_diff").abs() > mileage_tolerance)
            )
        ).alias("_new_group")
    )

    # Cumulative group ID per VIN
    sorted_df = sorted_df.with_columns(
        pl.col("_new_group").cast(pl.Int64).cum_sum().over(WarrantyClaim.vin).alias("_group_id")
    )

    # Min repair_date per group (for PK)
    sorted_df = sorted_df.with_columns(
        pl.col(WarrantyClaim.repair_date)
        .min()
        .over([WarrantyClaim.vin, "_group_id"])
        .alias("_group_min_date")
    )

    # Build PK: customer-vin-min_date-group_idx (0-based)
    sorted_df = sorted_df.with_columns(
        (
            pl.lit(customer_id) + pl.lit("-")
            + pl.col(WarrantyClaim.vin) + pl.lit("-")
            + pl.col("_group_min_date").cast(pl.Utf8) + pl.lit("-")
            + (pl.col("_group_id") - 1).cast(pl.Utf8)
        ).alias(WarrantyClaim.repair_event_pk)
    )

    sorted_df = sorted_df.drop(["_date_diff", "_mileage_diff", "_new_group", "_group_id", "_group_min_date"])

    return pl.concat([sorted_df, ungroupable], how="diagonal")


# ═══════════════════════════════════════════════════════════════════════
# Transform
# ═══════════════════════════════════════════════════════════════════════
@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.c84c6c14-a283-4d6d-84cf-c03610793018",
        checks=WarrantyClaim.checks("Audi FG"),
    ),
    excel_hr=Input("ri.foundry.main.dataset.a3fcd965-4537-48f6-9935-df84f7189ec2"),
    labor_item=Input("ri.foundry.main.dataset.004ac027-99ec-49dc-bccd-e5f3f3485c55"),
    part_item=Input("ri.foundry.main.dataset.7c0a9d1d-91a7-4e3d-8714-65afcccb8f7c"),
    extra_item=Input("ri.foundry.main.dataset.bfbc6d6e-401c-42ef-94d1-4f4453e6b150"),
)
def compute(
    output_dataset: LightweightOutput,
    excel_hr: LightweightInput,
    labor_item: LightweightInput,
    part_item: LightweightInput,
    extra_item: LightweightInput,
):
    df = excel_hr.polars()
    labor_df = labor_item.polars()
    part_df = part_item.polars()
    extra_df = extra_item.polars()

    partial_voc_pair = df.filter(
        pl.col("harmonizer_voc_code").is_null()
        != pl.col("harmonizer_voc").is_null()
    )
    if partial_voc_pair.height > 0:
        raise ValueError(
            "harmonizer_voc_code and harmonizer_voc must both be populated "
            "or both be null"
        )

    # ══════════════════════════════════════════════════════════════════
    # PART A: Base Claims (6,580 rows from Excel HR)
    # ══════════════════════════════════════════════════════════════════

    # ─── A1: Aggregate labor costs by claim_pk ────────────────────────
    labor_costs = labor_df.group_by("claim_pk").agg(
        pl.col("labor_cost").sum().alias(WarrantyClaim.labor_cost),
        pl.col("labor_cost_usd").sum().alias(WarrantyClaim.labor_cost_usd),
        pl.col("labor_cost_tf").sum().alias(WarrantyClaim.labor_cost_tf),
        pl.col("labor_cost_usd_tf").sum().alias(WarrantyClaim.labor_cost_usd_tf),
    )

    # ─── A2: Aggregate part costs by claim_pk ─────────────────────────
    part_costs = part_df.group_by("claim_pk").agg(
        pl.col("part_cost").sum().alias(WarrantyClaim.part_cost),
        pl.col("part_cost_usd").sum().alias(WarrantyClaim.part_cost_usd),
        pl.col("part_cost_tf").sum().alias(WarrantyClaim.part_cost_tf),
        pl.col("part_cost_usd_tf").sum().alias(WarrantyClaim.part_cost_usd_tf),
    )

    # ─── A3: Build base claims ────────────────────────────────────────
    base = df.select(
        pl.col("harmonizer_claim_pk").alias(WarrantyClaim.claim_pk),
        _dealer_claim_id_expr().alias(WarrantyClaim.claim_id),
        pl.col("harmonizer_vin").alias(WarrantyClaim.vin),
        pl.lit(Customer.AUDI).alias(WarrantyClaim.customer_id),
        pl.col("harmonizer_claim_category").alias(WarrantyClaim.claim_category),
        pl.col("harmonizer_mileage").alias(WarrantyClaim.mileage),
        pl.col("harmonizer_mileage_type").alias(WarrantyClaim.mileage_type),
        pl.col("harmonizer_repair_date").alias(WarrantyClaim.repair_date),
        pl.lit(None).cast(pl.Date).alias(WarrantyClaim.occurrence_date),
        pl.lit(None).cast(pl.Date).alias(WarrantyClaim.received_date),
        pl.col("country_name").alias(WarrantyClaim.country_name),
        pl.col("country_ISO_alpha2").alias(WarrantyClaim.country_ISO_alpha2),
        pl.col("harmonizer_market").alias(WarrantyClaim.market),
        pl.col("harmonizer_source_invoice_id").alias(WarrantyClaim.invoice_id),
        pl.col("harmonizer_paid_date").alias(WarrantyClaim.invoice_date),
        pl.col("harmonizer_project").alias(WarrantyClaim.project),
        pl.col("harmonizer_currency_code").alias(WarrantyClaim.currency_code),
        pl.col("harmonizer_exchange_rate_to_usd").alias(WarrantyClaim.exchange_rate_to_usd),
        pl.lit(None).cast(pl.List(pl.Utf8)).alias(WarrantyClaim.serial_number),
        pl.lit(None).cast(pl.List(pl.Utf8)).alias(WarrantyClaim.dtc),
        pl.col("harmonizer_voc_code")
        .cast(pl.Utf8)
        .alias(WarrantyClaim.voc_code),
        pl.col("harmonizer_voc").cast(pl.Utf8).alias(WarrantyClaim.voc),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.city),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.state),
        # 정비소 코드(haendler_nr). Excel 원천 100% 보유, 1,711개 코드.
        repair_shop_id_expr("haendler_nr").alias(WarrantyClaim.repair_shop_id),
        pl.col("harmonizer_source_file_name").alias(WarrantyClaim.invoice_filename),
    )

    # ─── A4: JOIN labor + part costs ──────────────────────────────────
    base = (
        base
        .join(labor_costs, on=WarrantyClaim.claim_pk, how="left")
        .join(part_costs, on=WarrantyClaim.claim_pk, how="left")
    )

    # ─── A5: Fill null costs with 0, add extra_cost = 0, compute totals
    base = base.with_columns(
        pl.col(WarrantyClaim.labor_cost).fill_null(0.0),
        pl.col(WarrantyClaim.labor_cost_usd).fill_null(0.0),
        pl.col(WarrantyClaim.labor_cost_tf).fill_null(0.0),
        pl.col(WarrantyClaim.labor_cost_usd_tf).fill_null(0.0),
        pl.col(WarrantyClaim.part_cost).fill_null(0.0),
        pl.col(WarrantyClaim.part_cost_usd).fill_null(0.0),
        pl.col(WarrantyClaim.part_cost_tf).fill_null(0.0),
        pl.col(WarrantyClaim.part_cost_usd_tf).fill_null(0.0),
        pl.lit(0.0).alias(WarrantyClaim.extra_cost),
        pl.lit(0.0).alias(WarrantyClaim.extra_cost_usd),
        pl.lit(0.0).alias(WarrantyClaim.extra_cost_tf),
        pl.lit(0.0).alias(WarrantyClaim.extra_cost_usd_tf),
    )

    base = base.with_columns(
        (pl.col(WarrantyClaim.labor_cost) + pl.col(WarrantyClaim.part_cost) + pl.col(WarrantyClaim.extra_cost)).alias(WarrantyClaim.total_cost),
        (pl.col(WarrantyClaim.labor_cost_usd) + pl.col(WarrantyClaim.part_cost_usd) + pl.col(WarrantyClaim.extra_cost_usd)).alias(WarrantyClaim.total_cost_usd),
        (pl.col(WarrantyClaim.labor_cost_tf) + pl.col(WarrantyClaim.part_cost_tf) + pl.col(WarrantyClaim.extra_cost_tf)).alias(WarrantyClaim.total_cost_tf),
        (pl.col(WarrantyClaim.labor_cost_usd_tf) + pl.col(WarrantyClaim.part_cost_usd_tf) + pl.col(WarrantyClaim.extra_cost_usd_tf)).alias(WarrantyClaim.total_cost_usd_tf),
    )

    # ─── A6: Assign repair_event_pk (7-day OR 15km, aligned with Claim Validation) ──
    base = _assign_repair_event_pk(base, Customer.AUDI, REPAIR_EVENT_DATE_TOLERANCE_DAYS, REPAIR_EVENT_MILEAGE_TOLERANCE)

    # ─── A7: QMS 17자리 VIN 요건용 임시 VIN (claim_pk, repair_event_pk 생성 후) ──
    # 원천에 VIN이 없는 차량 claim만 채운다. 키는 VIN null 상태로 이미 만들어졌으므로 바뀌지 않는다.
    # Extra(freight) claim은 PART B에서 따로 만들어 VIN null을 유지한다.
    base = base.with_columns(pl.col(WarrantyClaim.vin).fill_null(NO_VIN_VEHICLE_PLACEHOLDER))

    # ══════════════════════════════════════════════════════════════════
    # PART B: Extra Claims (85 rows from Extra Item, HKMC pattern)
    # ══════════════════════════════════════════════════════════════════
    extra_claims = extra_df.select(
        pl.col("claim_pk").alias(WarrantyClaim.claim_pk),
        _freight_claim_id_expr().alias(WarrantyClaim.claim_id),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.vin),
        pl.col("customer_id").alias(WarrantyClaim.customer_id),
        pl.lit("General").alias(WarrantyClaim.claim_category),
        (
            pl.col("claim_pk")
            + pl.lit("-RE")
        ).alias(WarrantyClaim.repair_event_pk),
        pl.lit(None).cast(pl.Int64).alias(WarrantyClaim.mileage),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.mileage_type),
        pl.lit(None).cast(pl.Date).alias(WarrantyClaim.repair_date),
        pl.lit(None).cast(pl.Date).alias(WarrantyClaim.occurrence_date),
        pl.lit(None).cast(pl.Date).alias(WarrantyClaim.received_date),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.country_name),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.country_ISO_alpha2),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.market),
        pl.col("source_invoice_id").alias(WarrantyClaim.invoice_id),
        pl.col("paid_date").alias(WarrantyClaim.invoice_date),
        pl.col("project").alias(WarrantyClaim.project),
        # Costs: only extra
        pl.lit(0.0).alias(WarrantyClaim.labor_cost),
        pl.lit(0.0).alias(WarrantyClaim.part_cost),
        pl.col("extra_cost").alias(WarrantyClaim.extra_cost),
        pl.col("extra_cost").alias(WarrantyClaim.total_cost),
        pl.col("currency_code").alias(WarrantyClaim.currency_code),
        pl.col("exchange_rate_to_usd").alias(WarrantyClaim.exchange_rate_to_usd),
        pl.lit(0.0).alias(WarrantyClaim.labor_cost_usd),
        pl.lit(0.0).alias(WarrantyClaim.part_cost_usd),
        pl.col("extra_cost_usd").alias(WarrantyClaim.extra_cost_usd),
        pl.col("extra_cost_usd").alias(WarrantyClaim.total_cost_usd),
        pl.lit(0.0).alias(WarrantyClaim.labor_cost_tf),
        pl.lit(0.0).alias(WarrantyClaim.part_cost_tf),
        pl.col("extra_cost_tf").alias(WarrantyClaim.extra_cost_tf),
        pl.col("extra_cost_tf").alias(WarrantyClaim.total_cost_tf),
        pl.lit(0.0).alias(WarrantyClaim.labor_cost_usd_tf),
        pl.lit(0.0).alias(WarrantyClaim.part_cost_usd_tf),
        pl.col("extra_cost_usd_tf").alias(WarrantyClaim.extra_cost_usd_tf),
        pl.col("extra_cost_usd_tf").alias(WarrantyClaim.total_cost_usd_tf),
        pl.lit(None).cast(pl.List(pl.Utf8)).alias(WarrantyClaim.serial_number),
        pl.lit(None).cast(pl.List(pl.Utf8)).alias(WarrantyClaim.dtc),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.voc),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.city),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.state),
        pl.col("source_file_name").alias(WarrantyClaim.invoice_filename),
    )

    # ══════════════════════════════════════════════════════════════════
    # PART C: CONCAT + Final output
    # ══════════════════════════════════════════════════════════════════
    result = pl.concat([base, extra_claims], how="diagonal")
    # Repair Shop FK. Extra 클레임(인보이스 단위, NoVIN)은 repair_shop_id 가 null 이므로
    # concat_str 가 null 을 전파해 FK 도 null 이 된다.
    result = result.with_columns(
        repair_shop_pk_expr(Customer.AUDI).alias(WarrantyClaim.repair_shop_pk),
    )
    # claim 단위 TF: 라인아이템 TF 가 단일값이면 그 값, 혼재 시 실효 TF
    result = result.join(
        item_tf_bounds([labor_df, part_df, extra_df]),
        on=WarrantyClaim.claim_pk,
        how="left",
    ).with_columns(
        uniform_or_effective_tf_expr(
            pl.col(LINE_TF_MIN),
            pl.col(LINE_TF_MAX),
            pl.col(WarrantyClaim.total_cost_tf),
            pl.col(WarrantyClaim.total_cost),
        ).alias(WarrantyClaim.technical_factor),
    )
    result = result.select(WarrantyClaim.SCHEMA.names())

    _require_claim_id(result)

    output_dataset.write_table(result)


# ═══════════════════════════════════════════════════════════════════════
# Helpers: claim_id
# ═══════════════════════════════════════════════════════════════════════
def _normalize_claim_id_part(column: str) -> pl.Expr:
    """앞뒤 공백을 지우고 안쪽 연속 공백을 구분자 하나로 바꾼다. 앞자리 0은 보존한다."""
    return (
        pl.col(column)
        .cast(pl.Utf8)
        .str.strip_chars()
        .str.replace_all(CLAIM_ID_WHITESPACE_PATTERN, CLAIM_ID_SEPARATOR)
    )


def _dealer_claim_id_expr() -> pl.Expr:
    """Excel claim: "{haendler_nr}-{antrags_nr}" (예: 27669-202650056401, 25A05-60208-02)."""
    return pl.concat_str(
        [_normalize_claim_id_part("haendler_nr"), _normalize_claim_id_part("antrags_nr")],
        separator=CLAIM_ID_SEPARATOR,
    )


def _freight_claim_id_expr() -> pl.Expr:
    """freight claim: "FREIGHT-{b_nr}" (예: FREIGHT-B849671). b_nr은 claim_pk에서 꺼낸다."""
    return pl.lit(FREIGHT_CLAIM_ID_PREFIX) + pl.col("claim_pk").str.extract(
        EXTRA_CLAIM_PK_B_NR_PATTERN, 1
    )


def _require_claim_id(result: pl.DataFrame) -> None:
    """딜러/신청 번호나 b_nr이 비어 claim_id가 null이 되면 화면 title이 사라지므로 실패시킨다."""
    missing = result.filter(
        pl.col(WarrantyClaim.claim_id).is_null()
        | (pl.col(WarrantyClaim.claim_id).str.strip_chars() == "")
    )
    if missing.height > 0:
        raise ValueError(
            f"{missing.height} AUDI FG claims have no claim_id: "
            f"{missing.get_column(WarrantyClaim.claim_pk).head(10).to_list()}"
        )
