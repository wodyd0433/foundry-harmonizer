"""Claim Derived Repair Shop — Warranty Claim에서 정비소 마스터를 만든다.

PAG를 뺀 나머지 고객사는 PAG Common Table 같은 정비소 상세 원천이 없다. 대신
Warranty Claim이 repair_shop_pk를 들고 있으므로, 정비소 단위로 집계해 Repair Shop
객체가 가리킬 행을 만든다. 이 테이블이 없으면 GM/BMW/VW/AUDI/FCA GSW claim의
repair_shop_pk는 가리킬 객체가 없어 링크가 비어 있게 된다.

고객사별로 무엇을 채울 수 있나
---------------------------
- 정비소 이름/권역: GM만 딜러 마스터(VITM·Bolt·E101A)를 제공한다. FCA GSW의
  repair_workshop은 실측 결과 dealer_id_number를 그대로 복사한 값이라 이름으로
  쓰지 않는다. BMW·VW·AUDI는 인보이스에 코드만 있어 null이다.
- 도시/국가: Warranty Claim에 있는 값을 쓴다(GM만 채워져 있다).
- 주소/좌표: 어떤 고객사도 제공하지 않아 null이다. 지도 레이어에는 PAG만 찍힌다.
- 교체 모듈 수량과 handling/landing 비용: Warranty Claim 스키마에 없어 null이다
  (extra_cost는 total에 포함되어 있다). 자세한 내용은 schemas/_cost_metrics.py.

PAG를 제외하는 이유
-----------------
PAG는 딜러 마스터 조인과 교체 수량까지 반영한 자체 테이블(PAG Repair Shop)이
있어 여기서 다시 만들면 값이 더 빈약해진다. merge_repair_shop.py가 두 테이블을
union한다.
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

from ...schemas._cost_metrics import (
    claim_aggregation_exprs,
    claim_null_cost_columns,
    round_cost_columns,
)
from ...schemas.customer import Customer
from ...schemas.repair_shop import RepairShop
from ...schemas.warranty_claim import WarrantyClaim
from ..gm._repair_shop import E101A_DEALER_CODE, VITM_DEALER_CODE, gm_dealer_attributes, gm_dealer_master

WARRANTY_CLAIM = "ri.foundry.main.dataset.2a81761b-38d7-4f71-9a7c-c2a778bc8d9d"
GM_VITM_QDAP = "ri.foundry.main.dataset.a8b4f52c-9124-4d65-80e6-f8250d8c3fd7"
GM_BOLT_QDAP = "ri.foundry.main.dataset.59379cf6-d8fa-4faf-9bb9-d777d75df815"
GM_E101A_QDAP = "ri.foundry.main.dataset.28fcc50d-a31d-4c4a-9fa2-446c7e62ab57"
CLAIM_DERIVED_REPAIR_SHOP = "ri.foundry.main.dataset.adc82ea3-b564-4905-bfdf-e335aee9caf5"

# 자체 정비소 테이블이 있어 여기서 만들지 않는 고객사.
EXCLUDED_CUSTOMERS = (Customer.PAG,)

# 정비소가 한 곳도 없으면 upstream Warranty Claim의 repair_shop_pk가 전부 비었다는
# 뜻이다. 빈 SNAPSHOT으로 Repair Shop 객체를 비우지 않도록 빌드를 실패시킨다.
MIN_REPAIR_SHOP_COUNT = 1

# Warranty Claim 쪽 지역 정보. 딜러 마스터 값과 구분하려고 접두어를 붙인다.
CLAIM_CITY = "_claim_city"
CLAIM_COUNTRY_ISO = "_claim_country_iso_alpha2"
CLAIM_COUNTRY_NAME = "_claim_country_name"


@transform.using(
    output=Output(
        CLAIM_DERIVED_REPAIR_SHOP,
        checks=[
            *RepairShop.checks(prefix="Claim derived"),
            Check(
                E.group_by().count().gte(MIN_REPAIR_SHOP_COUNT),
                "Claim derived - Repair shop table is not empty",
                on_error="FAIL",
            ),
        ],
    ),
    warranty_claim=Input(WARRANTY_CLAIM),
    gm_vitm=Input(GM_VITM_QDAP),
    gm_bolt=Input(GM_BOLT_QDAP),
    gm_e101a=Input(GM_E101A_QDAP),
)
def compute(
    output: LightweightOutput,
    warranty_claim: LightweightInput,
    gm_vitm: LightweightInput,
    gm_bolt: LightweightInput,
    gm_e101a: LightweightInput,
) -> None:
    claims = _linkable_claims(warranty_claim.polars())
    dealer_master = gm_dealer_master(
        [
            gm_dealer_attributes(
                gm_vitm.polars(),
                code_column=VITM_DEALER_CODE,
                name_column="repair_dealer_name",
                city_column="repair_dealer_city",
                region_column="repair_dealer_region",
                country_column="repair_dealer_country",
            ),
            gm_dealer_attributes(
                gm_bolt.polars(),
                code_column=VITM_DEALER_CODE,
                name_column="repair_dealer_name",
                city_column="repair_dealer_city",
                region_column="repair_dealer_region",
                country_column="repair_dealer_country",
            ),
            gm_dealer_attributes(
                gm_e101a.polars(),
                code_column=E101A_DEALER_CODE,
                name_column="dealer_name",
                city_column="city",
            ),
        ]
    )
    output.write_table(_build_repair_shops(claims, dealer_master))


def _linkable_claims(claims: pl.DataFrame) -> pl.DataFrame:
    """정비소를 알 수 있고 자체 테이블이 없는 고객사의 claim만 남긴다."""
    return claims.filter(
        pl.col(WarrantyClaim.repair_shop_pk).is_not_null()
        & ~pl.col(WarrantyClaim.customer_id).is_in(EXCLUDED_CUSTOMERS)
    )


def _build_repair_shops(claims: pl.DataFrame, dealer_master: pl.DataFrame) -> pl.DataFrame:
    """정비소 1곳당 1행으로 집계한 뒤 딜러 마스터 속성을 덧붙인다."""
    agg = claims.group_by(WarrantyClaim.repair_shop_pk).agg(
        pl.col(WarrantyClaim.repair_shop_id).drop_nulls().first(),
        pl.col(WarrantyClaim.customer_id).drop_nulls().first(),
        pl.col(WarrantyClaim.city).drop_nulls().first().alias(CLAIM_CITY),
        pl.col(WarrantyClaim.country_ISO_alpha2).drop_nulls().first().alias(CLAIM_COUNTRY_ISO),
        pl.col(WarrantyClaim.country_name).drop_nulls().first().alias(CLAIM_COUNTRY_NAME),
        pl.col(WarrantyClaim.claim_pk).n_unique().alias(RepairShop.claim_count),
        pl.col(WarrantyClaim.repair_date).min().alias(RepairShop.first_repair_date),
        pl.col(WarrantyClaim.repair_date).max().alias(RepairShop.last_repair_date),
        *claim_aggregation_exprs(),
    )

    return (
        agg.join(dealer_master, on=RepairShop.repair_shop_pk, how="left")
        .with_columns(
            # 딜러 마스터가 없는 고객사는 이름/권역이 null로 남는다.
            pl.coalesce(pl.col(RepairShop.city), pl.col(CLAIM_CITY)).alias(RepairShop.city),
            # 국가는 QMS 표준화를 거친 Warranty Claim 값을 우선한다(ISO와 이름의 짝을 맞춘다).
            pl.coalesce(
                pl.col(CLAIM_COUNTRY_ISO), pl.col(RepairShop.country_iso_alpha2)
            ).alias(RepairShop.country_iso_alpha2),
            pl.col(CLAIM_COUNTRY_NAME).alias(RepairShop.country_name),
            # 주소·좌표·교체 수량은 어떤 원천도 제공하지 않는다.
            pl.lit(None, dtype=pl.Utf8).alias(RepairShop.address),
            pl.lit(None, dtype=pl.Utf8).alias(RepairShop.location),
            pl.lit(None, dtype=pl.Int64).alias(RepairShop.invoiced_module_qty_sum),
            *claim_null_cost_columns(),
        )
        .pipe(round_cost_columns)
        .select(RepairShop.SCHEMA.names())
        .cast(RepairShop.SCHEMA)
        .sort(RepairShop.repair_shop_pk)
    )
