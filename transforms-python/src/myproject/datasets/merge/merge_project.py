import polars as pl
from ..shared import sanitize_nan
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.project import Project
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
        "Datasets/Ontology/Project from Warranty Claims",
        checks=Project.checks(),
    ),
    # warranty_claim 은 Project 스키마(project_pk/customer_id/project_id)가 아니라 40컬럼
    # WarrantyClaim 테이블이다. 여기에 Project.checks(project_pk PK + 3컬럼 schema equals)를
    # 걸면 항상 실패하여 프로젝트 테이블(AcpProject) 재빌드가 막힌다(신규 project 미반영).
    # 이 transform 은 아래에서 customer_id/project 만 select 해 project_pk 를 파생하므로
    # 입력 단 체크는 불필요. 출력에는 동일한 Project.checks 가 유지된다.
    warranty_claim=Input("ri.foundry.main.dataset.2a81761b-38d7-4f71-9a7c-c2a778bc8d9d"),
    existing_project=Input("ri.foundry.main.dataset.ef497de9-c236-4c0a-a569-18ce912654ff", checks=Project.checks(prefix="existing_project")),
)
def compute(
    output_dataset: LightweightOutput,
    warranty_claim: LightweightInput,
    existing_project: LightweightInput,
) -> None:
    """Authoritative, complete list of projects per customer backing AcpProject.

    The existing "[Master] Create Project Table" pipeline (-> ef497de9) unions
    per-customer sources and never had VW wired in, so VW (and JLR-X761) were
    missing and VW was filtered out of the ClaimGuard Explore screen.

    This dataset is the UNION of:
      * the common Warranty Claim (2a81761b), which has every customer that has
        any warranty claim - including VW (MEB_VW, Invalid_VW); and
      * the existing project table (ef497de9), so no currently-listed project is
        lost (e.g. VOLVO-313H, which has no warranty claims).

    project_pk = "{customer_id}-{project}" matches the existing format, so the
    two sources dedupe cleanly on the primary key. customer_id maps to the
    Customer object type (AcpCustomer).
    """
    from_claims = (
        warranty_claim.polars(lazy=True)
        .select([Project.customer_id, "project"])
        .filter(
            pl.col(Project.customer_id).is_not_null()
            & pl.col("project").is_not_null()
        )
        .with_columns(
            pl.concat_str([pl.col(Project.customer_id), pl.col("project")], separator="-").alias(
                Project.project_pk
            ),
            pl.col("project").alias(Project.project_id),
        )
        .select(Project.SCHEMA.names())
    )

    from_existing = (
        existing_project.polars(lazy=True)
        .select(Project.SCHEMA.names())
        .filter(pl.col(Project.project_pk).is_not_null())
    )

    result = (
        pl.concat([from_existing, from_claims], how="vertical")
        .unique(subset=[Project.project_pk])
        .cast(Project.SCHEMA)
    )
    output_dataset.write_table(sanitize_nan(result))
