"""VW Field General (VW FG) 모듈 공통 상수.

VW Field General Invoice Parser 에서 전처리된 VW Claims Initial 데이터를
표준 Harmonized 스키마로 변환하는 데 필요한 상수 및 유틸리티.

[VW Field Action (vw/_constants.py) 과의 주요 차이점]
- 입력: VW Claims Initial (전처리 완료, project/exchange_rate 이미 할당)
  → Module PN→PJT 매핑 불필요 (upstream 에서 처리됨)
- 환율: 행별 개별 환율 (고정값 아님) — Claims Initial 의 `exchange_rate` 컬럼
- invoice_date: 실제값 사용 (합성 날짜 불필요) — Claims Initial 의 `invoice_date` 컬럼
- PK suffix: "-General" (VW FA "-Specific" 와 동일 패턴, VW-FG- 접두사 방식 폐기)
- claim_category: "General" (VW FA 는 "Action")
- Negotiated TF: 미적용 (최초 청구 금액 검증 목적)

[customer_id — OEM 기반 동적 매핑]
VW FA 의 customer_id_expr(brand 기반) 와 동일한 결과를 반환하되,
FG 는 brand 컬럼 대신 oem 컬럼을 사용한다.
  - VW / VW_USA → VW_VW
  - SKODA       → VW_SKODA
  - SEAT        → VW_SEAT

[PK 설계 — Phase 3: invoice_pk 에서 project 제거 (AUDI FG 방식)]
모든 PK 에 customer_id 를 포함하여 OEM 별 구분을 보장한다.
  - claim_pk: "{customer_id}-{vin}-{note_number}-{running_number}-General"
  - repair_event_pk: "{customer_id}-{vin}-{repair_date}-General"
  - line_item_pk: claim_pk + "-PART"/"-LABOR"/"-EXTRA"
  - invoice_pk: "{customer_id}-{note_number}-{invoice_date}-General"
    → AUDI FG 와 동일하게 project 를 PK 에서 제외. 동일 인보이스의 모든 프로젝트 통합.
  - project_pk: "{customer_id}-{project}" (category 무관, Specific/General 공유)
  - freight_claim_pk: "{customer_id}-NoVIN-{note_number}-FREIGHT-General"
  - freight_repair_event_pk: freight_claim_pk + "-RE"

과거 PK_PREFIX("VW-FG-") 접두사 방식에서, VW FA 와 동일한 접미사("-General")
방식으로 전환. project_pk 는 접미사 없이 Project 객체 PK 와 직접 매칭.

선결: 모든 PK 함수는 pl.col("customer_id") 를 참조하므로,
호출 전에 customer_id 컬럼이 사전 계산되어 있어야 한다.
  - 소스(VW Claims Initial)에서 직접 읽는 transform: customer_id_expr() 사용
  - Warranty Claim OUTPUT 에서 읽는 transform: 이미 customer_id 컬럼 존재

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
CLAIM_CATEGORY = "General"  # VW Field Action = "Action"
COMPONENT = "Module"        # Volvo 동일

# ── Invoice Type 필터 ────────────────────────────────────────────────────────
# Credit 인보이스 제외: Debit 인보이스만 시스템에 포함.
# Credit 인보이스가 도착하면 기존 Debit 검증 결과가 상계되는 문제 방지.
# 원본 데이터(VW Claims Initial)에는 Credit 데이터가 보존됨.
DEBIT_INVOICE_TYPE = "Debit"

# ── PK category suffix (VW FA 의 "-Specific" 와 동일 패턴) ─────────────────
# 과거 PK_PREFIX = "VW-FG" 접두사 방식 → 접미사("-General") 방식으로 전환.
# VW FA(_constants.py)의 repair_event_pk_expr / claim_pk_expr 가 "-Specific"
# 접미사를 붙이는 것과 동일한 패턴. Project PK 는 접미사 없이 공유.
PK_CATEGORY_SUFFIX = "General"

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


# ── OEM → customer_id 매핑 ───────────────────────────────────────────────────
# VW FA 의 customer_id_expr(brand 기반) 와 동일 결과, FG 는 oem 컬럼 사용.
OEM_TO_CUSTOMER_ID = {
    "VW": "VW_VW",
    "VW_USA": "VW_VW",
    "SKODA": "VW_SKODA",
    "SEAT": "VW_SEAT",
}
DEFAULT_CUSTOMER_ID = "VW_VW"


def customer_id_expr() -> pl.Expr:
    """oem → customer_id 매핑 (VW Claims Initial 소스용).

    VW FA 의 customer_id_expr(claims_lazy) 와 동일한 결과를 반환하되,
    FG 는 brand 컬럼 대신 oem 컬럼을 사용한다.
    """
    return pl.col("oem").replace(OEM_TO_CUSTOMER_ID, default=DEFAULT_CUSTOMER_ID)


# ── PK 생성 함수 (Phase 2: customer_id 포함) ─────────────────────────────────
# 모든 PK 함수는 pl.col("customer_id") 를 참조.
# 호출 전에 customer_id 컬럼이 사전 계산되어 있어야 한다.

def claim_pk_expr() -> pl.Expr:
    """VW FG claim_pk: "{customer_id}-{vin}-{note_number}-{running_number}-General"

    VW FA 의 claim_pk_expr 와 동일한 접미사 패턴. VW Claims Initial 의 각 행은
    (vin, note_number, running_number) 조합으로 고유하므로 별도의 sequence 생성 불필요.
    선결: customer_id 컬럼 존재.
    """
    return pl.concat_str(
        [
            pl.col("customer_id"),
            pl.lit("-"),
            pl.col("vin"),
            pl.lit("-"),
            pl.col("note_number"),
            pl.lit("-"),
            pl.col("running_number").cast(pl.Utf8),
            pl.lit(f"-{PK_CATEGORY_SUFFIX}"),
        ]
    )


def repair_event_pk_expr() -> pl.Expr:
    """VW FG repair_event_pk: "{customer_id}-{vin}-{repair_date}-General"

    VW FA 의 repair_event_pk_expr(category="Specific") 와 동일한 접미사 패턴.
    동일 (vin, repair_date) 를 공유하는 모든 claim 이 하나의 수리 이벤트로 집계됨.
    선결: customer_id 컬럼 존재.
    """
    return pl.concat_str(
        [
            pl.col("customer_id"),
            pl.lit("-"),
            pl.col("vin"),
            pl.lit("-"),
            pl.col("repair_date").cast(pl.Utf8),
            pl.lit(f"-{PK_CATEGORY_SUFFIX}"),
        ]
    )


def line_item_pk_expr(suffix: str) -> pl.Expr:
    """VW FG line item PK: claim_pk + "-{suffix}"

    suffix: "PART", "LABOR", "EXTRA"
    claim_pk 가 이미 "-General" 접미사를 포함하므로, 그 뒤에 item type suffix 추가.
    결과: "{customer_id}-{vin}-{note}-{running}-General-{suffix}"
    선결: customer_id 컬럼 존재 (claim_pk_expr 내부 참조).
    """
    return pl.concat_str(
        [
            claim_pk_expr(),
            pl.lit(f"-{suffix}"),
        ]
    )


def invoice_pk_expr() -> pl.Expr:
    """VW FG invoice_pk: "{customer_id}-{note_number}-{invoice_date}-General"

    AUDI FG 와 동일하게 project 를 PK 에서 제외하여 동일 인보이스의 모든 프로젝트를 통합.
    note_number 가 인보이스 식별자 역할.
    선결: customer_id 컬럼 존재.
    """
    return pl.concat_str(
        [
            pl.col("customer_id"),
            pl.lit("-"),
            pl.col("note_number"),
            pl.lit("-"),
            pl.col("invoice_date").cast(pl.Utf8),
            pl.lit(f"-{PK_CATEGORY_SUFFIX}"),
        ]
    )


# ── Common_Freightcost (AUDI FG 방식과 동일) ─────────────────────────────────
# 운송비를 별도 합성 클레임으로 생성하여 Invoice project 배열에 포함.
# SKODA 는 freight_cost_invoice 가 전부 NULL → 합성 클레임 미생성 (정상).
FREIGHT_PROJECT = "Common_Freightcost"
FREIGHT_VIN_PLACEHOLDER = "NoVIN"  # claim_pk 에만 사용; WarrantyClaim.vin = null


def freight_claim_pk_expr() -> pl.Expr:
    """Common_Freightcost 합성 클레임 PK: "{customer_id}-NoVIN-{note_number}-FREIGHT-General"

    AUDI FG 의 freight claim_pk 패턴 참조.
    선결: customer_id 컬럼 존재.
    """
    return pl.concat_str(
        [
            pl.col("customer_id"),
            pl.lit(f"-{FREIGHT_VIN_PLACEHOLDER}-"),
            pl.col("note_number"),
            pl.lit(f"-FREIGHT-{PK_CATEGORY_SUFFIX}"),
        ]
    )


def freight_repair_event_pk_expr() -> pl.Expr:
    """Common_Freightcost 합성 수리이벤트 PK: freight_claim_pk + "-RE"

    AUDI FG 와 동일하게 freight 클레임마다 고유 repair_event_pk 부여.
    선결: customer_id 컬럼 존재.
    """
    return pl.concat_str(
        [
            freight_claim_pk_expr(),
            pl.lit("-RE"),
        ]
    )


# ── 프로젝트 매핑 ────────────────────────────────────────────────────────────
# VW FG Claims Initial 에는 이미 `project` 컬럼이 할당되어 있음.
# 가능한 프로젝트 목록 (참조용 — 소스 데이터 기준):
VALID_PROJECTS = [
    "MEB",
    "MEB EVO",
    "E-UP",
    "non_lges",
]


def project_pk_expr() -> pl.Expr:
    """project_pk: "{customer_id}-{project}" — Project 객체 PK 와 직접 매칭.

    VW FA 의 project_pk 와 동일한 포맷. category suffix 없이 Specific/General 공유.
    "[Master] Create Project Table" 파이프라인이 생성하는 Project 객체의 PK 포맷과 정확히 일치.
    customer_id 포함으로 동일 project(MEB) 를 사용하는 서로 다른 OEM 이 구분됨.
    선결: customer_id 컬럼 존재.
    """
    return pl.concat_str(
        [
            pl.col("customer_id"),
            pl.lit("-"),
            pl.col("project"),
        ]
    )
