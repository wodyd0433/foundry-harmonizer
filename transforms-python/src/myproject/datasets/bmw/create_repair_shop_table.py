"""BMW Repair Shop — BMW Warranty Claim을 정비소 단위로 집계한다.

BMW 인보이스는 정비소 코드(Dealer_number)만 제공하고 이름·주소·좌표가 없어
repair_shop_name과 location은 null로 남는다. 딜러 마스터가 확보되면
gm/create_repair_shop_table.py처럼 조인을 붙이면 된다.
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

BMW_WARRANTY_CLAIM = "ri.foundry.main.dataset.eb3e81c7-1606-44b0-bff4-bd2a848e9032"
BMW_REPAIR_SHOP = "ri.foundry.main.dataset.09ccac7b-a869-476d-bc44-49c760330df3"

MIN_REPAIR_SHOP_COUNT = 1


@transform.using(
    output=Output(
        BMW_REPAIR_SHOP,
        checks=[
            *RepairShop.checks(prefix=Customer.BMW),
            Check(
                E.group_by().count().gte(MIN_REPAIR_SHOP_COUNT),
                f"{Customer.BMW} - Repair shop table is not empty",
                on_error="FAIL",
            ),
        ],
    ),
    claims=Input(BMW_WARRANTY_CLAIM),
)
def compute(output: LightweightOutput, claims: LightweightInput) -> None:
    output.write_table(aggregate_repair_shops(claims.polars()))
