"""GM 정비소(딜러) 식별과 속성 추출을 GM 계열 transform이 공유하는 로직.

GM은 소스마다 정비소 코드 형식이 다르다. VITM/Bolt 인보이스는
'{region}-{dealer}/{BAC}' 복합값(repairing_dealer_code)이고, E101A는 BAC만
(repair_dealer_bac) 준다. 같은 정비소가 소스에 따라 다른 키를 갖지 않도록 BAC만
남기는 규칙을 이 모듈이 한 번만 정의한다.

실측: VITM 1,830개 코드 → BAC 1,830개로 1:1, Bolt 1,880개 → 1,880개로 1:1,
E101A BAC 1,106개 중 636개가 VITM과 공유된다.

딜러 속성
--------
VITM/Bolt는 이름·도시·주·국가·권역을 모두 제공하고 E101A는 이름·도시·주까지만
제공한다. 세 소스를 union한 뒤 BAC별 첫 non-null을 취해 정비소 마스터를 만든다.
같은 BAC에 표기가 조금씩 다른 이름이 섞여 있어(Bolt 실측 BAC 1,880개 vs 이름
1,901개) 첫 non-null 규칙이 필요하다.
"""

import polars as pl

from ...schemas.customer import Customer
from ...schemas.repair_shop import RepairShop
from ..repair_shop_from_claims import DEALER_MASTER_SCHEMA
from ..shared import repair_shop_id_expr, repair_shop_pk_expr

# 소스별 정비소 코드 컬럼
VITM_DEALER_CODE = "repairing_dealer_code"
E101A_DEALER_CODE = "repair_dealer_bac"


def gm_repair_shop_id_expr(code_column: str) -> pl.Expr:
    """정비소 코드에서 BAC만 남긴다. '/'가 없으면 값을 그대로 쓴다."""
    return repair_shop_id_expr(code_column).str.replace(r"^.*/", "")


def gm_dealer_attributes(
    df: pl.DataFrame,
    *,
    code_column: str,
    name_column: str,
    city_column: str,
    region_column: str | None = None,
    country_column: str | None = None,
) -> pl.DataFrame:
    """딜러 속성을 Repair Shop 컬럼 이름으로 투영한다.

    소스가 제공하지 않는 컬럼은 null로 채워 세 소스의 모양을 맞춘다.
    """
    return df.select(
        repair_shop_pk_expr(Customer.GM, gm_repair_shop_id_expr(code_column)).alias(
            RepairShop.repair_shop_pk
        ),
        pl.col(name_column).cast(pl.Utf8, strict=False).alias(RepairShop.repair_shop_name),
        pl.col(city_column).cast(pl.Utf8, strict=False).alias(RepairShop.city),
        _optional(df, region_column).alias(RepairShop.region),
        _optional(df, country_column).alias(RepairShop.country_iso_alpha2),
    )


def gm_dealer_master(frames: list[pl.DataFrame]) -> pl.DataFrame:
    """BAC 1개당 1행인 딜러 마스터. 소스별로 값이 비어 있어 첫 non-null을 취한다."""
    return (
        pl.concat(frames, how="vertical")
        .filter(pl.col(RepairShop.repair_shop_pk).is_not_null())
        .group_by(RepairShop.repair_shop_pk)
        .agg(
            pl.col(RepairShop.repair_shop_name).drop_nulls().first(),
            pl.col(RepairShop.city).drop_nulls().first(),
            pl.col(RepairShop.region).drop_nulls().first(),
            pl.col(RepairShop.country_iso_alpha2).drop_nulls().first(),
        )
        .select(DEALER_MASTER_SCHEMA.names())
        .cast(DEALER_MASTER_SCHEMA)
    )


def _optional(df: pl.DataFrame, column: str | None) -> pl.Expr:
    """소스에 없는 컬럼은 null Utf8로 대체한다."""
    if column is None or column not in df.columns:
        return pl.lit(None, dtype=pl.Utf8)
    return pl.col(column).cast(pl.Utf8, strict=False)
