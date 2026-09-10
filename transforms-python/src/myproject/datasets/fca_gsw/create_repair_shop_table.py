"""FCA GSW Repair Shop — FCA GSW Warranty Claim을 정비소 단위로 집계한다.

GSW 인보이스의 repair_workshop 컬럼은 이름처럼 보이지만 실측 결과 dealer_id_number를
그대로 복사한 값이라 정비소 이름으로 쓰지 않는다. 따라서 repair_shop_name은 null이고,
주소·좌표도 원천에 없다.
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

from ...schemas.customer import Customer
from ...schemas.repair_shop import RepairShop
from ..repair_shop_from_claims import aggregate_repair_shops

FCA_GSW_WARRANTY_CLAIM = "ri.foundry.main.dataset.f8e3d108-d407-4ca3-8fc5-74807d552c04"
FCA_GSW_REPAIR_SHOP = "ri.foundry.main.dataset.c355bffd-4c4d-49a3-bc82-013c579a3f4e"

CUSTOMER_LABEL = f"{Customer.FCA} GSW"
MIN_REPAIR_SHOP_COUNT = 1


@transform.using(
    output=Output(
        FCA_GSW_REPAIR_SHOP,
        checks=[
            *RepairShop.checks(prefix=CUSTOMER_LABEL),
            Check(
                E.group_by().count().gte(MIN_REPAIR_SHOP_COUNT),
                f"{CUSTOMER_LABEL} - Repair shop table is not empty",
                on_error="FAIL",
            ),
        ],
    ),
    claims=Input(FCA_GSW_WARRANTY_CLAIM),
)
def compute(output: LightweightOutput, claims: LightweightInput) -> None:
    output.write_table(aggregate_repair_shops(claims.polars()))
