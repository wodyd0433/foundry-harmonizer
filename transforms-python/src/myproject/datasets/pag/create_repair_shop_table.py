"""PAG Repair Shop — Common Table을 정비소 단위로 집계한다.

Grain은 정비소 1곳당 1행이다. 지도 기본 화면(전체 기간)에서 바로 색을 칠할 수
있도록 대표 지표를 여기에 denormalize한다. 연도별 값은 grain이 달라서
create_repair_shop_yearly_cost.py로 분리했다.

이 테이블은 고객사별 테이블이고, 온톨로지가 읽는 Repair Shop 데이터셋은
merge_repair_shop.py가 고객사별 테이블을 union해서 만든다. 객체 타입의
multi-datasource는 같은 primary key에 서로 다른 속성을 join해 붙이는 기능이라
스키마가 같은 고객사별 테이블을 행 단위로 이어 붙이는 데는 쓸 수 없다.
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

from ...schemas._cost_metrics import round_cost_columns
from ...schemas.customer import Customer
from ...schemas.repair_shop import RepairShop
from ._pk import REPAIR_SHOP_ID, pag_repair_shop_pk_expr
from ._repair_shop import measure_exprs, prepare, shop_attribute_exprs

COMMON_TABLE = "ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357"
PAG_REPAIR_SHOP = "ri.foundry.main.dataset.f7074d72-d688-4744-abc9-155b814b7335"

# 정비소가 한 곳도 없으면 upstream이 비었거나 집계 키가 깨진 것이다. 빈 SNAPSHOT을
# 커밋해 다운스트림 Repair Shop 테이블을 비우지 않도록 빌드를 실패시킨다.
MIN_REPAIR_SHOP_COUNT = 1


@transform.using(
    output=Output(
        PAG_REPAIR_SHOP,
        checks=[
            *RepairShop.checks(prefix=Customer.PAG),
            Check(
                E.group_by().count().gte(MIN_REPAIR_SHOP_COUNT),
                f"{Customer.PAG} - Repair shop table is not empty",
                on_error="FAIL",
            ),
        ],
    ),
    common=Input(COMMON_TABLE),
)
def compute(output: LightweightOutput, common: LightweightInput) -> None:
    common_table = prepare(common.polars())
    output.write_table(_aggregate_repair_shops(common_table))


def _aggregate_repair_shops(common_table: pl.DataFrame) -> pl.DataFrame:
    """Common Table을 정비소 1곳당 1행으로 집계한다."""
    agg = common_table.group_by(REPAIR_SHOP_ID).agg(
        *shop_attribute_exprs(),
        *measure_exprs(),
    )
    return (
        agg.with_columns(
            pag_repair_shop_pk_expr().alias(RepairShop.repair_shop_pk),
            pl.col(REPAIR_SHOP_ID).alias(RepairShop.repair_shop_id),
            pl.lit(Customer.PAG).alias(RepairShop.customer_id),
        )
        .pipe(round_cost_columns)
        .select(RepairShop.SCHEMA.names())
        .cast(RepairShop.SCHEMA)
        # NaN → null 치환은 온톨로지 데이터셋을 만드는 merge_repair_shop.py가 담당한다.
        .sort(RepairShop.repair_shop_pk)
    )
