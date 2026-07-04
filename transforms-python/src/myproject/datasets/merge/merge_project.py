import polars as pl
from ..shared import sanitize_nan
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.project import Project


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.744520da-8de4-46e6-8760-926dc650af04",
        checks=Project.checks(),
    ),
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
