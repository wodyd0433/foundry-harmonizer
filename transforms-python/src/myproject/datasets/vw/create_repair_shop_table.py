"""VW Repair Shop — VW 그룹 4개 파이프라인의 Warranty Claim을 정비소 단위로 집계한다.

왜 파이프라인별로 나누지 않는가
----------------------------
Repair Shop의 pk는 '{customer_id}-{dealer_number}'이고 VW 그룹의 customer_id는
브랜드(VW_VW / VW_SKODA / VW_SEAT / VW_AUDI) 단위다. 같은 브랜드의 claim이
Field Specific · Field General · Field Action · Audi Field General에 흩어져 있어
파이프라인별 테이블을 만들면 같은 정비소가 여러 행으로 나뉜다. 실측상 VW_AUDI
660곳, VW_VW 382곳, VW_SKODA 219곳이 두 개 이상 파이프라인에 등장하므로 merge에서
primary key expectation이 깨진다. 그래서 네 파이프라인을 먼저 합친 뒤 집계한다.

VW 인보이스는 정비소 코드만 제공해 이름·주소·좌표는 null이다.
"""

from transforms import expectations as E
from transforms.api import (
    Check,
    Input,
    LightweightInput,
    LightweightOutput,
    Output,
    transform,
)

from ...schemas.repair_shop import RepairShop
from ..repair_shop_from_claims import aggregate_repair_shops, claim_frames

VW_FIELD_SPECIFIC_WARRANTY_CLAIM = "ri.foundry.main.dataset.2627055c-0676-423d-bfa3-c519573dfbea"
VW_FIELD_GENERAL_WARRANTY_CLAIM = "ri.foundry.main.dataset.47a97a8c-b772-4b22-ab84-3bde575e3b80"
VW_FIELD_ACTION_WARRANTY_CLAIM = "ri.foundry.main.dataset.f5428f01-b19c-4b62-931a-453f75cb4658"
AUDI_FIELD_GENERAL_WARRANTY_CLAIM = "ri.foundry.main.dataset.c84c6c14-a283-4d6d-84cf-c03610793018"
VW_REPAIR_SHOP = "ri.foundry.main.dataset.63f4ba39-04bb-4c71-83ef-2e34429a53f0"

CUSTOMER_LABEL = "VW Group"
MIN_REPAIR_SHOP_COUNT = 1


@transform.using(
    output=Output(
        VW_REPAIR_SHOP,
        checks=[
            *RepairShop.checks(prefix=CUSTOMER_LABEL),
            Check(
                E.group_by().count().gte(MIN_REPAIR_SHOP_COUNT),
                f"{CUSTOMER_LABEL} - Repair shop table is not empty",
                on_error="FAIL",
            ),
        ],
    ),
    field_specific=Input(VW_FIELD_SPECIFIC_WARRANTY_CLAIM),
    field_general=Input(VW_FIELD_GENERAL_WARRANTY_CLAIM),
    field_action=Input(VW_FIELD_ACTION_WARRANTY_CLAIM),
    audi_field_general=Input(AUDI_FIELD_GENERAL_WARRANTY_CLAIM),
)
def compute(
    output: LightweightOutput,
    field_specific: LightweightInput,
    field_general: LightweightInput,
    field_action: LightweightInput,
    audi_field_general: LightweightInput,
) -> None:
    claims = claim_frames(
        field_specific.polars(),
        field_general.polars(),
        field_action.polars(),
        audi_field_general.polars(),
    )
    output.write_table(aggregate_repair_shops(claims))
