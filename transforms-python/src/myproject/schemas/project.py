import polars as pl
from transforms.api import Check
from transforms import expectations as E


class Project:
    """Distinct list of projects per customer.

    Backs the ``AcpProject`` object type (used by the ClaimGuard customer/project
    filter). ``project_pk`` is ``"{customer_id}-{project}"`` which matches the
    primary key format produced by the existing "[Master] Create Project Table"
    pipeline, so overlapping projects dedupe cleanly when this dataset is used as
    an additional datasource on the object type.
    """

    SCHEMA = pl.Schema(
        {
            "project_pk": pl.Utf8,
            "customer_id": pl.Utf8,
            "project_id": pl.Utf8,
        }
    )

    (
        project_pk,
        customer_id,
        project_id,
    ) = SCHEMA.names()

    @staticmethod
    def checks(prefix: str = "") -> list[Check]:
        label = f"{prefix} - " if prefix else ""
        return [
            Check(E.primary_key(Project.project_pk), f"{label}Primary key", on_error="FAIL"),
            Check(E.schema().equals(Project.SCHEMA), f"{label}Schema", on_error="FAIL"),
        ]
