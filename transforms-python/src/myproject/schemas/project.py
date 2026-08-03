"""Project 데이터셋의 스키마와 검증 계약."""

import polars as pl
from transforms import expectations as E
from transforms.api import Check

from myproject.schemas._checks import check_label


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

    PRIMARY_KEY = "project_pk"

    (
        project_pk,
        customer_id,
        project_id,
    ) = SCHEMA.names()

    @classmethod
    def checks(cls, prefix: str = "") -> list[Check]:
        label = check_label(prefix)
        return [
            Check(E.primary_key(cls.PRIMARY_KEY), f"{label}Primary key", on_error="FAIL"),
            Check(E.schema().equals(cls.SCHEMA), f"{label}Schema", on_error="FAIL"),
        ]
