"""Shared RSA project / component mapping logic."""

# ---------------------------------------------------------------------------
# Defective_part_BIN (or Defective_part) → project mapping for X10 (427740)
# ---------------------------------------------------------------------------
_X10_PART_MAP = {
    "295B99236R": "BT4NR",
    "295B99908R": "BT4NR",
    "295B90751R": "BT4LR",
    "295B92190R": "BT4LR",
    "295B98465R": "BT4LR",
    "295B99078R": "BT4LR",
    "293A02054R": "BT4LR",
    "293A02596R": "BT4NR",
    "293A02614R": "BT4LR",
    "293A04390R": "BT4LR",
    "293A05536R": "BT4NR",
    "293A06032R": "BT4NR",
    "293A07185R": "BT4NR",
    "293A07689R": "BT4NR",
    "293A08504R": "BT4NR",
    "293A09267R": "BT4NR",
    "293A09896R": "BT4NR",
}

# ---------------------------------------------------------------------------
# Set_Label → project mapping for X10 (last-resort fallback)
#
# 근거:
#   - "REPROG BMS XLR"       : BMS 리프로그래밍 (XLR 모듈) → BT4XLR (사용자 확인)
#   - "MODULE LONG RANGE *"  : Long Range 모듈 교체          → BT4LR
#   - "MODULE NORM RANGE *"  : Normal Range 모듈 교체        → BT4NR
#   - "MOD NORM RANG *"      : 동일 (약어)                   → BT4NR
#
# 미확인 항목 (추후 추가 예정):
#   - "BMS VE"               : 미확인 (NaN→NaN 포함, 김성은님 확인 중)
#   - "REPROG BMS LR+NR"     : LR/NR 혼합 표기, 미확인
# ---------------------------------------------------------------------------
_X10_SET_LABEL_MAP = {
    "REPROG BMS XLR":           "BT4XLR",
    "MODULE LONG RANGE X10_X61": "BT4LR",
    "MODULE NORM RANGE X10_X09": "BT4NR",
    "MOD NORM RANG X10_X09 X61": "BT4NR",
}

# ---------------------------------------------------------------------------
# Vehicle_project prefix → project
# ---------------------------------------------------------------------------
_VEHICLE_PROJECT_MAP = {
    "X61": "BT1",
    "X62": "BT1",
    "X38": "BT2LR",
    "X09": "BT3",
    "X07": "BT6",
    "XJB": "BT9",
}

# ---------------------------------------------------------------------------
# Vehicle_plant keyword → project
# ---------------------------------------------------------------------------
_PLANT_MAP = {
    "DOUAI": None,  # handled separately (BCB / HCB)
    "FLINS": "BT4XLR",
    "VALLADOLID": "BT9",
    "NOVO": "BT6",
    "PALENCIA": "BT9",
    # BATILLY (SOVAB): 세션22 폴란드(418236) CS 확인 — HCB 87kWh, 모듈
    # 295B91978R로 DOUAI의 HCB 라인과 동일 배터리. Poland는 Vehicle_plant
    # 기준으로만 판정하므로(Vehicle_project는 안 봄) 이 매핑만으로 충분.
    # 한국(427740)은 별도 기준(Vehicle_project)으로 판정하며 이번 변경과
    # 무관 — 두 사이트는 서로 다른 판정 기준을 그대로 유지하기로 사용자 확인.
    "BATILLY": "EV2020(HCB)",
}

# ---------------------------------------------------------------------------
# Defective_part_BIN values that override component to "BMS"
# ---------------------------------------------------------------------------
_BMS_PARTS = {
    "293A02054R",
    "293A02596R",
    "293A02614R",
    "293A04390R",
    "293A05536R",
    "293A06032R",
    "293A07185R",
    "293A07396R",
    "293A07689R",
    "293A07927R",
    "293A08221R",
    "293A08504R",
    "293A09267R",
    "293A09896R",
}

# ---------------------------------------------------------------------------
# project → component
# ---------------------------------------------------------------------------
_COMPONENT_MAP = {
    "BT1": "Pack",
    "BT2": "Pack",
    "BT2LR": "Pack",
    "BT3": "Module",
    "BT4LR": "Module",
    "BT4NR": "Module",
    "BT4XLR": "Module",
    "BT6": "Module",
    "BT9": "Module",
    "EV2020(BCB)": "Module",
    "EV2020(HCB)": "Module",
}

# ---------------------------------------------------------------------------
# 유효하지 않은 부품번호 sentinel 값
# ---------------------------------------------------------------------------
_EMPTY_PART_SENTINELS = {"", "-", "NAN"}


def determine_project(
    vehicle_project: str | None,
    vehicle_plant: str | None,
    vehicle_body: str | None,
    defective_part_bin: str | None,
    supplier_account: str | None = None,
    defective_part: str | None = None,
    set_label: str | None = None,
) -> str:
    """Determine project based on Supplier_account routing:

    - Supplier_account 418236 → Vehicle_plant based matching only
    - Supplier_account 427740 → Vehicle_project based matching
                                 (X10의 경우 3단계 fallback: BIN → part → set_label)
    - Otherwise → try both (plant first, then project)

    If nothing matches → "Non LGES Project"
    """

    sa = str(supplier_account).strip() if supplier_account else None

    if sa == "418236":
        # --- Only Vehicle_plant based matching ---
        return _match_by_plant(vehicle_plant, vehicle_body)

    if sa == "427740":
        # --- Vehicle_project based matching (X10: 3단계 fallback) ---
        return _match_by_project(
            vehicle_project, defective_part_bin, defective_part, set_label
        )

    # --- Fallback: try both (project first, then plant) ---
    result = _match_by_project(
        vehicle_project, defective_part_bin, defective_part, set_label
    )
    if result != "Non LGES Project":
        return result
    return _match_by_plant(vehicle_plant, vehicle_body)


def _match_by_plant(vehicle_plant: str | None, vehicle_body: str | None) -> str:
    """Match project by Vehicle_plant."""
    if vehicle_plant:
        plant_upper = vehicle_plant.upper()

        if "DOUAI" in plant_upper:
            if vehicle_body and "BCB" in vehicle_body.upper():
                return "EV2020(BCB)"
            elif vehicle_body and "HCB" in vehicle_body.upper():
                return "EV2020(HCB)"
        elif "FLINS" in plant_upper:
            return "BT4XLR"
        elif "VALLADOLID" in plant_upper:
            return "BT9"
        elif "NOVO" in plant_upper:
            return "BT6"
        elif "PALENCIA" in plant_upper:
            return "BT9"
        elif "BATILLY" in plant_upper:
            return "EV2020(HCB)"

    return "Non LGES Project"


def _lookup_x10_part(part: str | None) -> str | None:
    """단일 부품번호를 _X10_PART_MAP에서 조회. 유효하지 않으면 None 반환."""
    if part:
        key = part.strip().upper()
        if key not in _EMPTY_PART_SENTINELS:
            return _X10_PART_MAP.get(key)
    return None


def _match_by_project(
    vehicle_project: str | None,
    defective_part_bin: str | None,
    defective_part: str | None = None,
    set_label: str | None = None,
) -> str:
    """Match project by Vehicle_project prefix.

    X10 (427740) 전용 3단계 fallback:
      1. Defective_part_BIN  — 배터리 BIN 레벨 부품번호 (기본)
      2. Defective_part      — 차량 레벨 부품번호 (BIN이 "-"/NaN일 때)
      3. Set_Label           — 작업 유형 레이블 (부품번호 모두 없을 때)
    """
    if vehicle_project:
        vp_upper = vehicle_project.strip().upper()
        for prefix, proj in _VEHICLE_PROJECT_MAP.items():
            if vp_upper.startswith(prefix):
                return proj

        # X10: 3단계 fallback
        if vp_upper.startswith("X10"):
            # Step 1: Defective_part_BIN
            proj = _lookup_x10_part(defective_part_bin)
            if proj:
                return proj

            # Step 2: Defective_part (BIN 컬럼이 비어있을 때 차량 레벨 컬럼 사용)
            proj = _lookup_x10_part(defective_part)
            if proj:
                return proj

            # Step 3: Set_Label (부품번호로도 매핑 불가한 경우 — REPROG 등)
            if set_label:
                proj = _X10_SET_LABEL_MAP.get(set_label.strip())
                if proj:
                    return proj

    return "Non LGES Project"


def determine_component(project: str | None, defective_part_bin: str | None = None) -> str | None:
    """Determine component based on project and defective part.

    Priority:
    1. If defective_part_bin is in _BMS_PARTS → "BMS"
    2. Otherwise → lookup project in _COMPONENT_MAP
    """
    if defective_part_bin:
        part_key = defective_part_bin.strip().upper()
        if part_key in _BMS_PARTS:
            return "BMS"

    if project is None:
        return None
    return _COMPONENT_MAP.get(project)
