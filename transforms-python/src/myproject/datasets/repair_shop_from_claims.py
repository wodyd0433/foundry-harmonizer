"""고객사별 Warranty Claim을 Repair Shop 테이블로 집계하는 공통 로직.

PAG는 Common Table에 정비소 이름·주소·좌표·교체 수량이 모두 있어 자체 로직
(pag/_repair_shop.py)으로 훨씬 풍부한 테이블을 만든다. 나머지 고객사는 그런 원천이
없어 harmonized Warranty Claim에서 집계한다. 고객사마다 같은 집계식을 복사하면
한쪽만 수정되어 지표가 조용히 어긋나므로 여기서 한 번만 정의한다.

grain 주의
---------
Repair Shop의 pk는 '{customer_id}-{정비소 코드}'다. VW 그룹은 같은 customer_id
(VW_VW 등)의 claim이 Field Specific / Field General / Field Action 세 파이프라인에
흩어져 있고, 실측상 VW_AUDI 660곳·VW_VW 382곳·VW_SKODA 219곳이 두 개 이상
파이프라인에 등장한다. 파이프라인별로 테이블을 만들면 pk가 중복되어 merge에서
primary key expectation이 깨지므로, 한 customer_id의 claim은 모두 모아 한 번에
이 함수에 넘겨야 한다.

채울 수 없는 값
--------------
Warranty Claim은 handling/landing을 extra_cost 하나로 합쳐 들고 있어(total에는
포함되어 있다) 두 base의 비용 지표를 채울 수 없고, 교체 모듈 수량이 없어 per_part
지표와 invoiced_module_qty_sum도 채울 수 없다. 주소와 좌표도 어떤 고객사 인보이스도
제공하지 않는다. 이런 컬럼은 0이 아니라 null로 둔다.
"""

import polars as pl

from ..schemas._cost_metrics import (
    claim_aggregation_exprs,
    claim_null_cost_columns,
    round_cost_columns,
)
from ..schemas.repair_shop import RepairShop
from ..schemas.warranty_claim import WarrantyClaim

# 집계에 필요한 Warranty Claim 컬럼. 여러 파이프라인을 union할 때 투영 기준으로 쓴다.
CLAIM_COLUMNS = (
    WarrantyClaim.claim_pk,
    WarrantyClaim.customer_id,
    WarrantyClaim.repair_date,
    WarrantyClaim.city,
    WarrantyClaim.country_ISO_alpha2,
    WarrantyClaim.country_name,
    WarrantyClaim.repair_shop_id,
    WarrantyClaim.repair_shop_pk,
    WarrantyClaim.part_cost_usd,
    WarrantyClaim.part_cost_usd_tf,
    WarrantyClaim.labor_cost_usd,
    WarrantyClaim.labor_cost_usd_tf,
    WarrantyClaim.total_cost_usd,
    WarrantyClaim.total_cost_usd_tf,
)

# 딜러 마스터를 제공하는 고객사(현재 GM)가 맞춰야 하는 계약.
DEALER_MASTER_SCHEMA = pl.Schema(
    {
        RepairShop.repair_shop_pk: pl.Utf8,
        RepairShop.repair_shop_name: pl.Utf8,
        RepairShop.city: pl.Utf8,
        RepairShop.region: pl.Utf8,
        RepairShop.country_iso_alpha2: pl.Utf8,
    }
)

# Warranty Claim 쪽 지역 정보. 딜러 마스터 값과 구분하려고 접두어를 붙인다.
_CLAIM_CITY = "_claim_city"
_CLAIM_COUNTRY_ISO = "_claim_country_iso_alpha2"
_CLAIM_COUNTRY_NAME = "_claim_country_name"


def claim_frames(*claims: pl.DataFrame) -> pl.DataFrame:
    """여러 파이프라인의 Warranty Claim을 집계에 필요한 컬럼만 남겨 합친다."""
    return pl.concat([df.select(CLAIM_COLUMNS) for df in claims], how="vertical")


def empty_dealer_master() -> pl.DataFrame:
    """딜러 마스터가 없는 고객사용 빈 프레임. left join 결과가 전부 null이 된다."""
    return pl.DataFrame(schema=DEALER_MASTER_SCHEMA)


def aggregate_repair_shops(
    claims: pl.DataFrame,
    dealer_master: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Warranty Claim을 정비소 1곳당 1행으로 집계한 Repair Shop 테이블."""
    master = empty_dealer_master() if dealer_master is None else dealer_master
    agg = _aggregate(_linkable_claims(claims))
    return _finalize(agg.join(master, on=RepairShop.repair_shop_pk, how="left"))


def _linkable_claims(claims: pl.DataFrame) -> pl.DataFrame:
    """정비소를 알 수 있는 claim만 남긴다."""
    return claims.filter(pl.col(WarrantyClaim.repair_shop_pk).is_not_null())


def _aggregate(claims: pl.DataFrame) -> pl.DataFrame:
    return claims.group_by(WarrantyClaim.repair_shop_pk).agg(
        pl.col(WarrantyClaim.repair_shop_id).drop_nulls().first(),
        pl.col(WarrantyClaim.customer_id).drop_nulls().first(),
        pl.col(WarrantyClaim.city).drop_nulls().first().alias(_CLAIM_CITY),
        pl.col(WarrantyClaim.country_ISO_alpha2).drop_nulls().first().alias(_CLAIM_COUNTRY_ISO),
        pl.col(WarrantyClaim.country_name).drop_nulls().first().alias(_CLAIM_COUNTRY_NAME),
        pl.col(WarrantyClaim.claim_pk).n_unique().alias(RepairShop.claim_count),
        pl.col(WarrantyClaim.repair_date).min().alias(RepairShop.first_repair_date),
        pl.col(WarrantyClaim.repair_date).max().alias(RepairShop.last_repair_date),
        *claim_aggregation_exprs(),
    )


def _finalize(enriched: pl.DataFrame) -> pl.DataFrame:
    return (
        enriched.with_columns(
            # 딜러 마스터가 없는 고객사는 이름·권역이 null로 남는다.
            pl.coalesce(pl.col(RepairShop.city), pl.col(_CLAIM_CITY)).alias(RepairShop.city),
            # 국가는 QMS 표준화를 거친 Warranty Claim 값을 우선해 ISO와 이름의 짝을 맞춘다.
            pl.coalesce(pl.col(_CLAIM_COUNTRY_ISO), pl.col(RepairShop.country_iso_alpha2)).alias(
                RepairShop.country_iso_alpha2
            ),
            pl.col(_CLAIM_COUNTRY_NAME).alias(RepairShop.country_name),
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
