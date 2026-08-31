"""PAG Repair Shop — Common Table을 정비소 단위로 집계한다.

Grain은 정비소 1곳당 1행이다. 지도 기본 화면(전체 기간)에서 바로 색을 칠할 수
있도록 대표 지표를 여기에 denormalize한다. 연도별 값은 grain이 달라서
create_repair_shop_yearly_cost.py로 분리했다.
"""

import polars as pl
from transforms.api import Input, Output, transform

from ...schemas._cost_metrics import round_cost_columns
from ...schemas.customer import Customer
from ...schemas.repair_shop import RepairShop
from ._pk import REPAIR_SHOP_ID, pag_repair_shop_pk_expr
from ._repair_shop import measure_exprs, prepare, shop_attribute_exprs

COMMON_TABLE = "ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357"
PAG_REPAIR_SHOP = (
    "/LG Energy Solution-33d359/[application] Agentic Claim Processing"
    "/Datasets/Customers/PAG/6. Harmonize/PAG Repair Shop"
)


@transform.using(
    output=Output(PAG_REPAIR_SHOP, checks=RepairShop.checks(prefix=Customer.PAG)),
    common=Input(COMMON_TABLE),
)
def compute(output, common):
    cm = prepare(common.polars())

    agg = cm.group_by(REPAIR_SHOP_ID).agg(
        *shop_attribute_exprs(),
        *measure_exprs(),
    )

    result = (
        agg.with_columns(
            pag_repair_shop_pk_expr().alias(RepairShop.repair_shop_pk),
            pl.col(REPAIR_SHOP_ID).alias(RepairShop.repair_shop_id),
            pl.lit(Customer.PAG).alias(RepairShop.customer_id),
        )
        .pipe(round_cost_columns)
        .select(RepairShop.SCHEMA.names())
        .cast(RepairShop.SCHEMA)
        .sort(RepairShop.repair_shop_pk)
    )

    output.write_table(result)
