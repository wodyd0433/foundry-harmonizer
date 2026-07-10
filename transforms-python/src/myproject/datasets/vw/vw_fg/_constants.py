"""VW Field General (VW FG) 모듈 공통 상수.

VW Field General Invoice Parser 에서 전처리된 VW Claims Initial 데이터를
표준 Harmonized 스키마로 변환하는 데 필요한 상수 및 유틸리티.

[VW Field Action (vw/_constants.py) 과의 주요 차이점]
- 입력: VW Claims Initial (전처리 완료, project/exchange_rate 이미 할당)
  → Module PN→PJT 매핑 불필요 (upstream 에서 처리됨)
- 환율: 행별 개별 환율 (고정값 아님) — Claims Initial 의 `exchange_rate` 컬럼
- invoice_date: 실제값 사용 (합성 날짜 불필요) — Claims Initial 의 `invoice_date` 컬럼
- PK prefix: "VW-FG-" (VW Field Action "VW-" 와 충돌 방지)
- claim_category: "General" (VW FA 는 "Action")
- Negotiated TF: 미적용 (최초 청구 금액 검증 목적)

[PK 설계]
- claim_pk: "VW-FG-{vin}-{note_number}-{running_number}"
  → note_number 는 인보이스 단위, running_number 는 행 단위 시퀀스
- repair_event_pk: "VW-FG-{vin}-{repair_date}"
  → (vin, repair_date) 그룹이 하나의 수리 이벤트
- line_item_pk: claim_pk + "-PART"/"-LABOR"/"-EXTRA"
  → claim_pk 가 행 단위 고유이므로 line item PK 도 고유
- invoice_pk: "VW-FG-{project}-{invoice_date}-{note_number}"
  → note_number = invoice 식별자

[Cost 컬럼 매핑 — VW Claims Initial → 표준 스키마]
- `material_cost_before_tf` → `part_cost` (TF=100 raw)
- `labour_cost_before_tf` → `labor_cost` (TF=100 raw)
- `additional_cost_before_tf` → `extra_cost` (TF=100 raw)
- `material_cost_tf` → `part_cost_tf` (post-TF 청구액)
- `labour_cost_tf` → `labor_cost_tf` (post-TF 청구액)
- `additional_cost_tf` → `extra_cost_tf` (post-TF 청구액)
- `*_before_tf_usd` → `*_cost_usd` (TF=100 USD 환산)
- `*_tf_usd` → `*_cost_usd_tf` (post-TF USD 환산)
"""

import polars as pl

# ── 분류 ─────────────────────────────────────────────────────────────────────
# NOTE: customer_id 는 schemas.customer.Customer.VW 를 직접 사용합니다.
CLAIM_CATEGORY = "General"  # VW Field Action = "Action"
COMPONENT = "Module"        # Volvo 동일

# ── PK prefix ────────────────────────────────────────────────────────────────
PK_PREFIX = "VW-FG"

# ── Item 코드 ────────────────────────────────────────────────────────────────
LABOR_CODE = "labor"   # labour_operation 이 전체 null → 상수값 사용
EXTRA_CODE = "OTHER"   # PSA 동일

# ── Mileage 단위 ─────────────────────────────────────────────────────────────
DEFAULT_MILEAGE_TYPE = "kilometer"

# ── 입력 데이터셋 RID ─────────────────────────────────────────────────────────
VW_CLAIMS_INITIAL_RID = "ri.foundry.main.dataset.fb1b45e7-34ef-46ea-929b-1cae7f35d63d"

# ── 출력 데이터셋 RID ─────────────────────────────────────────────────────────
OUTPUT_WARRANTY_CLAIM = "ri.foundry.main.dataset.47a97a8c-b772-4b22-ab84-3bde575e3b80"
OUTPUT_REPAIR_EVENT = "ri.foundry.main.dataset.385f4af6-0038-4be7-b7f5-506147f22893"
OUTPUT_VEHICLE = "ri.foundry.main.dataset.fcfa0c0b-4d51-4342-bac4-5efed923c25f"
OUTPUT_CLAIM_PART_ITEM = "ri.foundry.main.dataset.0e4147a9-60a6-40ef-926b-5dbd9cac9059"
OUTPUT_CLAIM_LABOR_ITEM = "ri.foundry.main.dataset.1f4c64aa-d876-4973-a810-d98a96518345"
OUTPUT_CLAIM_EXTRA_ITEM = "ri.foundry.main.dataset.3abf4e37-ae53-4f1e-b1c9-31bc60604586"
OUTPUT_INVOICE = "ri.foundry.main.dataset.294d8a3e-1e9d-4796-ae9c-f5af1e6e145c"
OUTPUT_INVOICE_CLAIM_LINK = "ri.foundry.main.dataset.307e8533-ffd0-4406-b380-e78b948d188b"
OUTPUT_INVOICE_PROJECT_LINK = "ri.foundry.main.dataset.d0a6d3ed-407d-4b24-a572-27bb2eca0e2f"


# ── PK 생성 함수 ─────────────────────────────────────────────────────────────

def claim_pk_expr() -> pl.Expr:
    """VW FG claim_pk: "VW-FG-{vin}-{note_number}-{running_number}"

    VW Claims Initial 의 각 행은 (vin, note_number, running_number) 조합으로
    고유하므로 별도의 sequence 생성 불필요.
    """
    return pl.concat_str(
        [
            pl.lit(f"{PK_PREFIX}-"),
            pl.col("vin"),
            pl.lit("-"),
            pl.col("note_number"),
            pl.lit("-"),
            pl.col("running_number").cast(pl.Utf8),
        ]
    )


def repair_event_pk_expr() -> pl.Expr:
    """VW FG repair_event_pk: "VW-FG-{vin}-{repair_date}"

    동일 (vin, repair_date) 를 공유하는 모든 claim 이 하나의 수리 이벤트로 집계됨.
    """
    return pl.concat_str(
        [
            pl.lit(f"{PK_PREFIX}-"),
            pl.col("vin"),
            pl.lit("-"),
            pl.col("repair_date").cast(pl.Utf8),
        ]
    )


def line_item_pk_expr(suffix: str) -> pl.Expr:
    """VW FG line item PK: claim_pk + "-{suffix}"

    suffix: "PART", "LABOR", "EXTRA"
    claim_pk 가 행 단위 고유이므로 suffix 로 item 타입 구분만 추가하면 됨.
    """
    return pl.concat_str(
        [
            claim_pk_expr(),
            pl.lit(f"-{suffix}"),
        ]
    )


def invoice_pk_expr() -> pl.Expr:
    """VW FG invoice_pk: "VW-FG-{project}-{invoice_date}-{note_number}"

    note_number 가 인보이스 식별자 역할. project + invoice_date 로 그룹화.
    """
    return pl.concat_str(
        [
            pl.lit(f"{PK_PREFIX}-"),
            pl.col("project"),
            pl.lit("-"),
            pl.col("invoice_date").cast(pl.Utf8),
            pl.lit("-"),
            pl.col("note_number"),
        ]
    )


# ── 프로젝트 매핑 ────────────────────────────────────────────────────────────
# VW FG Claims Initial 에는 이미 `project` 컬럼이 할당되어 있음.
# 가능한 프로젝트 목록 (참조용):
VALID_PROJECTS = [
    "MEB_VW",
    "MEB_VW_USA",
    "MEB_SKODA",
    "MEB_SEAT",
    "EVO_VW",
    "EVO_SKODA",
    "eUp_VW",
]


def project_pk_expr() -> pl.Expr:
    """project_pk: "VW-FG-{project}" — Invoice Project Link 에서 사용."""
    return pl.concat_str(
        [
            pl.lit(f"{PK_PREFIX}-"),
            pl.col("project"),
        ]
    )
