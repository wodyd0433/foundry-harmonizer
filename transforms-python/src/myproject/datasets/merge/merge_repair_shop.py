"""Repair Shop — 고객사별 Repair Shop 테이블을 온톨로지용 단일 테이블로 합친다.

현재는 정비소 마스터가 확보된 고객이 PAG뿐이라 입력이 하나다. 다른 고객사
정비소 데이터가 들어오면 merge_warranty_claim.py와 같은 방식으로 Input과 frames에
추가하기만 하면 된다. repair_shop_pk가 customer_id로 시작하므로 고객사 간
정비소 코드가 충돌하지 않는다.

왜 객체 타입에 고객사별 데이터셋을 여러 개 붙이지 않는가
--------------------------------------------------
객체 타입의 multi-datasource는 같은 primary key에 대해 서로 다른 속성 집합을
join해 붙이는 기능이다. 스키마가 같은 고객사별 테이블을 datasource로 나란히
붙이면 모든 속성이 두 datasource에 중복 매핑되어
OntologyMetadata:DuplicatePropertyTypeMappings로 거부된다. 행 단위 union은
이렇게 데이터 레이어에서 해야 한다.
"""

import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ...schemas.customer import Customer
from ...schemas.repair_shop import RepairShop
from ..shared import sanitize_nan

PAG_REPAIR_SHOP = "ri.foundry.main.dataset.f7074d72-d688-4744-abc9-155b814b7335"
REPAIR_SHOP = "ri.foundry.main.dataset.13a390ff-21d1-4127-827b-1b3fce6731ad"


@transform.using(
    output_dataset=Output(REPAIR_SHOP, checks=RepairShop.checks()),
    pag_dataset=Input(PAG_REPAIR_SHOP, checks=RepairShop.checks(prefix=Customer.PAG)),
)
def compute(
    output_dataset: LightweightOutput,
    pag_dataset: LightweightInput,
) -> None:
    frames = [
        pag_dataset.polars(),
    ]
    # 고객사별로 먼저 투영해 누락된 필드가 해당 고객사에서 바로 드러나게 한다.
    standardized = [_standardize(df) for df in frames]
    result = pl.concat(standardized, how="vertical")
    output_dataset.write_table(sanitize_nan(result))


def _standardize(df: pl.DataFrame) -> pl.DataFrame:
    return df.select(RepairShop.SCHEMA.names()).cast(RepairShop.SCHEMA)
