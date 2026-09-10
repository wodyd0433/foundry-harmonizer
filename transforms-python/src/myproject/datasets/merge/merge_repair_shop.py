"""Repair Shop — 고객사별 Repair Shop 테이블을 온톨로지용 단일 테이블로 합친다.

merge_warranty_claim.py와 같은 구조다. 고객사 정비소 테이블이 생기면 Input과
frames에 추가하기만 하면 된다. repair_shop_pk가 customer_id로 시작하므로 고객사 간
정비소 코드는 충돌하지 않는다.

VW 입력이 브랜드별이 아니라 그룹 하나인 이유는 vw/create_repair_shop_table.py의
docstring을 참고한다(같은 브랜드 claim이 여러 파이프라인에 흩어져 있어 pk 중복을
막으려면 브랜드 단위로 한 번에 집계해야 한다).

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
GM_REPAIR_SHOP = "ri.foundry.main.dataset.02c45de2-8bd0-4974-be41-ab79eca898d8"
BMW_REPAIR_SHOP = "ri.foundry.main.dataset.09ccac7b-a869-476d-bc44-49c760330df3"
FCA_GSW_REPAIR_SHOP = "ri.foundry.main.dataset.c355bffd-4c4d-49a3-bc82-013c579a3f4e"
VW_REPAIR_SHOP = "ri.foundry.main.dataset.63f4ba39-04bb-4c71-83ef-2e34429a53f0"
REPAIR_SHOP = "ri.foundry.main.dataset.13a390ff-21d1-4127-827b-1b3fce6731ad"

FCA_GSW_LABEL = f"{Customer.FCA} GSW"
VW_GROUP_LABEL = "VW Group"


@transform.using(
    output_dataset=Output(REPAIR_SHOP, checks=RepairShop.checks()),
    pag_dataset=Input(PAG_REPAIR_SHOP, checks=RepairShop.checks(prefix=Customer.PAG)),
    gm_dataset=Input(GM_REPAIR_SHOP, checks=RepairShop.checks(prefix=Customer.GM)),
    bmw_dataset=Input(BMW_REPAIR_SHOP, checks=RepairShop.checks(prefix=Customer.BMW)),
    fca_gsw_dataset=Input(FCA_GSW_REPAIR_SHOP, checks=RepairShop.checks(prefix=FCA_GSW_LABEL)),
    vw_dataset=Input(VW_REPAIR_SHOP, checks=RepairShop.checks(prefix=VW_GROUP_LABEL)),
)
def compute(
    output_dataset: LightweightOutput,
    pag_dataset: LightweightInput,
    gm_dataset: LightweightInput,
    bmw_dataset: LightweightInput,
    fca_gsw_dataset: LightweightInput,
    vw_dataset: LightweightInput,
) -> None:
    frames = [
        pag_dataset.polars(),
        gm_dataset.polars(),
        bmw_dataset.polars(),
        fca_gsw_dataset.polars(),
        vw_dataset.polars(),
    ]
    # 고객사별로 먼저 투영해 누락된 필드가 해당 고객사에서 바로 드러나게 한다.
    standardized = [_standardize(df) for df in frames]
    result = pl.concat(standardized, how="vertical")
    output_dataset.write_table(sanitize_nan(result))


def _standardize(df: pl.DataFrame) -> pl.DataFrame:
    return df.select(RepairShop.SCHEMA.names()).cast(RepairShop.SCHEMA)
