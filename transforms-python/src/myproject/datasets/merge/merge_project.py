"""VW 그룹 Project 테이블 ("VW Project", 744520da).

병합 Warranty Claim(2a81761b, 전 OEM)에서 VW 그룹(customer_id LIKE 'VW%')만 골라
distinct 프로젝트를 뽑아 ``{customer_id}-{project}`` PK 형태의 Project 목록을 만든다.
이 테이블은 마스터 ``[Master] Create Project Table`` (Pipeline Builder) 의 Union input
으로 들어가 최종 ``Project`` 데이터셋(AcpProject 단일 소스)에 VW 그룹 프로젝트를 공급한다.

입력 히스토리:
  - 과거: 병합 Warranty Claim(전 OEM) → AcpProject 추가 datasource 로 직접 사용.
  - 이후: FA 전용 VW Warranty Claim(2627055c)으로 좁혀 VW 전용 per-OEM 테이블화.
  - 현재: 다시 병합 Warranty Claim(2a81761b)으로 넓히되 customer_id LIKE 'VW%' 필터로
    VW 그룹만 통과시킨다. FA 전용으로 좁혔을 때 AUDI FG(Audi 48V / C-BEV / J1 / MEB EVO
    / J1PA 등)와 VW FG 의 프로젝트가 Project 오브젝트에서 누락되어(FA AUDI 는 전부 MEB)
    다수의 Repair Event → Project 링크가 깨졌기 때문. VW 그룹 전체 project 커버리지를
    확보하기 위해 병합본으로 되돌린다.
"""
import polars as pl
from ..shared import sanitize_nan
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.project import Project


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.744520da-8de4-46e6-8760-926dc650af04",
        checks=Project.checks(),
    ),
    # 병합 Warranty Claim(전 OEM) — 아래에서 customer_id LIKE 'VW%' 로 VW 그룹만 필터.
    # FA 전용 VW Warranty Claim(2627055c)으로 좁히면 AUDI FG(Audi 48V/C-BEV/J1/MEB EVO
    # /J1PA 등) 및 VW FG 의 project 가 Project 오브젝트에서 누락되므로 병합본을 읽는다.
    warranty_claim=Input("ri.foundry.main.dataset.2a81761b-38d7-4f71-9a7c-c2a778bc8d9d"),
)
def compute(
    output_dataset: LightweightOutput,
    warranty_claim: LightweightInput,
) -> None:
    result = (
        warranty_claim.polars(lazy=True)
        .select([Project.customer_id, "project"])
        .filter(
            pl.col(Project.customer_id).is_not_null()
            & pl.col("project").is_not_null()
            # VW 그룹만 통과: FA/AUDI FG 는 VW_{brand}(VW_VW/VW_AUDI/VW_SKODA/VW_SEAT),
            # 미이관 VW FG 는 bare "VW". 둘 다 "VW" 로 시작하므로 starts_with 로 한정한다.
            # (전 OEM 병합본에서 나머지 10개 OEM 은 여기서 제외됨)
            & pl.col(Project.customer_id).str.starts_with("VW")
        )
        .with_columns(
            pl.col("project").alias(Project.project_id),
        )
        .with_columns(
            pl.concat_str(
                [pl.col(Project.customer_id), pl.col(Project.project_id)],
                separator="-",
            ).alias(Project.project_pk),
        )
        .select(Project.SCHEMA.names())
        .unique(subset=[Project.project_pk])
        .sort(Project.project_pk)
        .cast(Project.SCHEMA)
    )
    output_dataset.write_table(sanitize_nan(result))
