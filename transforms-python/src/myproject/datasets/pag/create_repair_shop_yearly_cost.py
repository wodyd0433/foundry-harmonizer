"""PAG Repair Shop Yearly Cost — Common Table을 정비소 × 수리 연도로 집계한다.

Grain은 (customer_id, repair_shop_id, repair_year)다. location과 정비소 식별
정보를 함께 denormalize하므로 이 데이터셋을 백킹하는 객체 타입을 지도 레이어로
바로 올릴 수 있다. repair_year로 필터한 뒤 avg_*_cost_* 속성으로 색을 칠하면
파생 속성이나 함수 없이 "특정 연도 단가 지도"가 만들어진다.
"""

import polars as pl
from transforms.api import Input, Output, transform

from ...schemas._cost_metrics import round_cost_columns
from ...schemas.customer import Customer
from ...schemas.repair_shop_yearly_cost import RepairShopYearlyCost
from ._pk import (
    REPAIR_SHOP_ID,
    REPAIR_YEAR,
    pag_repair_shop_pk_expr,
    pag_repair_shop_yearly_cost_pk_expr,
)
from ._repair_shop import (
    measure_exprs,
    prepare,
    shop_attribute_exprs,
    with_repair_year,
    year_boundary_exprs,
)

COMMON_TABLE = "ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357"
PAG_REPAIR_SHOP_YEARLY_COST = (
    "/LG Energy Solution-33d359/[application] Agentic Claim Processing"
    "/Datasets/Customers/PAG/6. Harmonize/PAG Repair Shop Yearly Cost"
)


@transform.using(
    output=Output(
        PAG_REPAIR_SHOP_YEARLY_COST,
        checks=RepairShopYearlyCost.checks(prefix=Customer.PAG),
    ),
    common=Input(COMMON_TABLE),
)
def compute(output, common):
    cm = with_repair_year(prepare(common.polars()))

    agg = cm.group_by([REPAIR_SHOP_ID, REPAIR_YEAR]).agg(
        *shop_attribute_exprs(),
        *measure_exprs(),
    )

    result = (
        agg.with_columns(
            pag_repair_shop_yearly_cost_pk_expr().alias(
                RepairShopYearlyCost.repair_shop_yearly_cost_pk
            ),
            pag_repair_shop_pk_expr().alias(RepairShopYearlyCost.repair_shop_pk),
            pl.col(REPAIR_SHOP_ID).alias(RepairShopYearlyCost.repair_shop_id),
            pl.lit(Customer.PAG).alias(RepairShopYearlyCost.customer_id),
            *year_boundary_exprs(),
        )
        .with_columns(
            # 정비소 이름이 없는(딜러 마스터 미매칭) 행은 정비소 코드로 대체한다.
            pl.concat_str(
                [
                    pl.coalesce(
                        pl.col(RepairShopYearlyCost.repair_shop_name),
                        pl.col(REPAIR_SHOP_ID),
                    ),
                    pl.lit(" ("),
                    pl.col(REPAIR_YEAR).cast(pl.Utf8),
                    pl.lit(")"),
                ]
            ).alias(RepairShopYearlyCost.title),
        )
        .pipe(round_cost_columns)
        .select(RepairShopYearlyCost.SCHEMA.names())
        .cast(RepairShopYearlyCost.SCHEMA)
        .sort([RepairShopYearlyCost.repair_shop_pk, RepairShopYearlyCost.repair_year])
    )

    output.write_table(result)
