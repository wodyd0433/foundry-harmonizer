"""VW 전용 Project 테이블 ("VW Project", 744520da).

VW Warranty Claim(2627055c, VW 전용 harmonized)에서 distinct 프로젝트를 뽑아
``{customer_id}-{project}`` PK 형태의 Project 목록을 만든다. 이 테이블은 마스터
``[Master] Create Project Table`` (Pipeline Builder) 의 Union input 으로 들어가
최종 ``Project`` 데이터셋(AcpProject 단일 소스)에 VW 그룹 프로젝트
(MEB_VW / Invalid_VW / MEB_SKODA / MEB_SEAT / Invalid_SEAT / MEB_AUDI)를 공급한다.

과거에는 병합 Warranty Claim(전 OEM)에서 뽑아 AcpProject 의 추가 datasource 로
직접 사용했으나, Ground Truth 를 ``Project`` 하나로 일원화하기 위해 (1) 입력을
VW Warranty Claim 으로 좁혀 **VW 전용 per-OEM 테이블**로 재활용하고 (2) 마스터
Union 을 거쳐 ``Project`` 로만 흘려보낸다. (customer_id 는 VW 유지.)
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
    # VW Warranty Claim (VW 전용 harmonized) — 전 OEM 병합본이 아니라 VW 만.
    warranty_claim=Input("ri.foundry.main.dataset.2627055c-0676-423d-bfa3-c519573dfbea"),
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
            # 방어적 한정. Phase 2 로 customer_id 가 VW_{brand}(VW_VW/VW_AUDI/VW_SKODA/
            # VW_SEAT) 이므로 "VW" 로 시작하는 VW 그룹만 통과시킨다.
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
