"""Repair Shop Yearly Cost — PAG Common Table을 정비소 × 수리 연도로 집계한다.

Grain은 (customer_id, repair_shop_id, repair_year)다. location과 정비소 식별
정보를 함께 denormalize하므로 이 데이터셋을 백킹하는 객체 타입을 지도 레이어로
바로 올릴 수 있다. repair_year로 필터한 뒤 avg_*_cost_* 속성으로 색을 칠하면
파생 속성이나 함수 없이 "특정 연도 단가 지도"가 만들어진다.

create_repair_shop_table.py와 마찬가지로 고객사별 테이블이며, 온톨로지가 읽는
Repair Shop Yearly Cost는 merge_repair_shop_yearly_cost.py가 union해서 만든다.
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
PAG_REPAIR_SHOP_YEARLY_COST = "ri.foundry.main.dataset.4f363f5e-0445-46e6-afc2-e976d98f861b"

# 연도별 행이 하나도 없으면 upstream이 비었거나 수리일 파싱이 전부 실패한 것이다.
# 빈 SNAPSHOT을 커밋해 다운스트림 지도 레이어를 비우지 않도록 빌드를 실패시킨다.
MIN_YEARLY_COST_COUNT = 1


@transform.using(
    output=Output(
        PAG_REPAIR_SHOP_YEARLY_COST,
        checks=[
            *RepairShopYearlyCost.checks(prefix=Customer.PAG),
            Check(
                E.group_by().count().gte(MIN_YEARLY_COST_COUNT),
                f"{Customer.PAG} - Repair shop yearly cost table is not empty",
                on_error="FAIL",
            ),
        ],
    ),
    common=Input(COMMON_TABLE),
)
def compute(output: LightweightOutput, common: LightweightInput) -> None:
    common_table = with_repair_year(prepare(common.polars()))
    output.write_table(_aggregate_yearly_cost(common_table))


def _aggregate_yearly_cost(common_table: pl.DataFrame) -> pl.DataFrame:
    """Common Table을 정비소 × 수리 연도 1행으로 집계한다."""
    agg = common_table.group_by([REPAIR_SHOP_ID, REPAIR_YEAR]).agg(
        *shop_attribute_exprs(),
        *measure_exprs(),
    )
    return (
        agg.with_columns(
            pag_repair_shop_yearly_cost_pk_expr().alias(
                RepairShopYearlyCost.repair_shop_yearly_cost_pk
            ),
            pag_repair_shop_pk_expr().alias(RepairShopYearlyCost.repair_shop_pk),
            pl.col(REPAIR_SHOP_ID).alias(RepairShopYearlyCost.repair_shop_id),
            pl.lit(Customer.PAG).alias(RepairShopYearlyCost.customer_id),
            *year_boundary_exprs(),
        )
        .with_columns(_title_expr())
        .pipe(round_cost_columns)
        .select(RepairShopYearlyCost.SCHEMA.names())
        .cast(RepairShopYearlyCost.SCHEMA)
        # NaN → null 치환은 merge_repair_shop_yearly_cost.py가 담당한다.
        .sort([RepairShopYearlyCost.repair_shop_pk, RepairShopYearlyCost.repair_year])
    )


def _title_expr() -> pl.Expr:
    """'{정비소} ({연도})' 형태의 표시 제목.

    정비소 이름이 없는(딜러 마스터 미매칭) 행은 정비소 코드로 대체한다.
    """
    return pl.concat_str(
        [
            pl.coalesce(
                pl.col(RepairShopYearlyCost.repair_shop_name),
                pl.col(REPAIR_SHOP_ID),
            ),
            pl.lit(" ("),
            pl.col(REPAIR_YEAR).cast(pl.Utf8),
            pl.lit(")"),
        ]
    ).alias(RepairShopYearlyCost.title)
