"""Repair Shop Yearly Cost — 고객사별 연도별 비용 테이블을 하나로 합친다.

merge_repair_shop.py와 같은 구조다. 고객사가 늘어나면 Input과 frames에 추가한다.
"""

import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ...schemas.customer import Customer
from ...schemas.repair_shop_yearly_cost import RepairShopYearlyCost
from ..shared import sanitize_nan

PAG_REPAIR_SHOP_YEARLY_COST = "ri.foundry.main.dataset.4f363f5e-0445-46e6-afc2-e976d98f861b"
REPAIR_SHOP_YEARLY_COST = "ri.foundry.main.dataset.71c71b22-06fb-4ff9-b62d-b47adb0436e3"


@transform.using(
    output_dataset=Output(REPAIR_SHOP_YEARLY_COST, checks=RepairShopYearlyCost.checks()),
    pag_dataset=Input(
        PAG_REPAIR_SHOP_YEARLY_COST,
        checks=RepairShopYearlyCost.checks(prefix=Customer.PAG),
    ),
)
def compute(
    output_dataset: LightweightOutput,
    pag_dataset: LightweightInput,
) -> None:
    frames = [
        pag_dataset.polars(),
    ]
    standardized = [_standardize(df) for df in frames]
    result = pl.concat(standardized, how="vertical")
    output_dataset.write_table(sanitize_nan(result))


def _standardize(df: pl.DataFrame) -> pl.DataFrame:
    return df.select(RepairShopYearlyCost.SCHEMA.names()).cast(RepairShopYearlyCost.SCHEMA)
