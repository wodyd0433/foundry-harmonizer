"""Shared RSA project / component mapping logic."""

# Defective_part_BIN → project mapping for Vehicle_project X10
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

# Vehicle_project prefix → project
_VEHICLE_PROJECT_MAP = {
    "X61": "BT1",
    "X62": "BT1",
    "X38": "BT2LR",
    "X09": "BT3",
    "X07": "BT6",
    "XJB": "BT9",
}

# Vehicle_plant keyword → project
_PLANT_MAP = {
    "DOUAI": None,  # handled separately (BCB / HCB)
    "FLINS": "BT4XLR",
    "VALLADOLID": "BT9",
    "NOVO": "BT6",
    "PALENCIA": "BT9",
}

# Defective_part_BIN values that override component to "BMS"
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

# project → component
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


def determine_project(
    vehicle_project: str | None,
    vehicle_plant: str | None,
    vehicle_body: str | None,
    defective_part_bin: str | None,
    supplier_account: str | None = None,
) -> str:
    """Determine project based on Supplier_account routing:

    - Supplier_account 418236 → Vehicle_plant based matching only
    - Supplier_account 427740 → Vehicle_project based matching only
    - Otherwise → try both (plant first, then project)

    If nothing matches → "Non LGES Project"
    """

    sa = str(supplier_account).strip() if supplier_account else None

    if sa == "418236":
        # --- Only Vehicle_plant based matching ---
        return _match_by_plant(vehicle_plant, vehicle_body)

    if sa == "427740":
        # --- Only Vehicle_project based matching ---
        return _match_by_project(vehicle_project, defective_part_bin)

    # --- Fallback: try both (project first, then plant) ---
    result = _match_by_project(vehicle_project, defective_part_bin)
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

    return "Non LGES Project"


def _match_by_project(vehicle_project: str | None, defective_part_bin: str | None) -> str:
    """Match project by Vehicle_project prefix."""
    if vehicle_project:
        vp_upper = vehicle_project.strip().upper()
        for prefix, proj in _VEHICLE_PROJECT_MAP.items():
            if vp_upper.startswith(prefix):
                return proj

        # X10: need to look up Defective_part_BIN
        if vp_upper.startswith("X10"):
            if defective_part_bin:
                part_key = defective_part_bin.strip().upper()
                proj = _X10_PART_MAP.get(part_key)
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
