"""GM Repair Shop — GM Warranty Claim을 정비소 단위로 집계한다.

GM은 유일하게 딜러 마스터를 제공하는 고객사다. VITM·Bolt는 이름·도시·주·국가·권역을,
E101A는 이름·도시·주까지 주므로 세 소스를 합쳐 BAC별 속성을 붙인다. 비용·건수 지표는
다른 고객사와 같은 규칙(repair_shop_from_claims)으로 집계한다.
"""

import polars as pl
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
from ._repair_shop import (
    E101A_DEALER_CODE,
    VITM_DEALER_CODE,
    gm_dealer_attributes,
    gm_dealer_master,
)

GM_WARRANTY_CLAIM = "ri.foundry.main.dataset.8233b34d-27d7-41f1-8641-12ddd8961b9d"
GM_VITM_QDAP = "ri.foundry.main.dataset.a8b4f52c-9124-4d65-80e6-f8250d8c3fd7"
GM_BOLT_QDAP = "ri.foundry.main.dataset.59379cf6-d8fa-4faf-9bb9-d777d75df815"
GM_E101A_QDAP = "ri.foundry.main.dataset.28fcc50d-a31d-4c4a-9fa2-446c7e62ab57"
GM_REPAIR_SHOP = "ri.foundry.main.dataset.02c45de2-8bd0-4974-be41-ab79eca898d8"

# 정비소가 한 곳도 없으면 upstream claim의 repair_shop_pk가 전부 비었다는 뜻이다.
# 빈 SNAPSHOT으로 다운스트림 Repair Shop을 비우지 않도록 빌드를 실패시킨다.
MIN_REPAIR_SHOP_COUNT = 1


@transform.using(
    output=Output(
        GM_REPAIR_SHOP,
        checks=[
            *RepairShop.checks(prefix=Customer.GM),
            Check(
                E.group_by().count().gte(MIN_REPAIR_SHOP_COUNT),
                f"{Customer.GM} - Repair shop table is not empty",
                on_error="FAIL",
            ),
        ],
    ),
    claims=Input(GM_WARRANTY_CLAIM),
    vitm=Input(GM_VITM_QDAP),
    bolt=Input(GM_BOLT_QDAP),
    e101a=Input(GM_E101A_QDAP),
)
def compute(
    output: LightweightOutput,
    claims: LightweightInput,
    vitm: LightweightInput,
    bolt: LightweightInput,
    e101a: LightweightInput,
) -> None:
    dealer_master = _dealer_master(vitm.polars(), bolt.polars(), e101a.polars())
    output.write_table(aggregate_repair_shops(claims.polars(), dealer_master))


def _dealer_master(vitm: pl.DataFrame, bolt: pl.DataFrame, e101a: pl.DataFrame) -> pl.DataFrame:
    """세 인보이스 소스의 딜러 속성을 BAC 기준으로 합친다."""
    return gm_dealer_master(
        [
            gm_dealer_attributes(
                vitm,
                code_column=VITM_DEALER_CODE,
                name_column="repair_dealer_name",
                city_column="repair_dealer_city",
                region_column="repair_dealer_region",
                country_column="repair_dealer_country",
            ),
            gm_dealer_attributes(
                bolt,
                code_column=VITM_DEALER_CODE,
                name_column="repair_dealer_name",
                city_column="repair_dealer_city",
                region_column="repair_dealer_region",
                country_column="repair_dealer_country",
            ),
            gm_dealer_attributes(
                e101a,
                code_column=E101A_DEALER_CODE,
                name_column="dealer_name",
                city_column="city",
            ),
        ]
    )
