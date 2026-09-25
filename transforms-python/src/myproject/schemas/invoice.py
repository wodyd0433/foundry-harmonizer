"""Invoice 및 Invoice link 데이터셋의 스키마와 검증 계약.

NOTE: InvoiceValidationAggregate 계약은 "[Repo] Contestable Aggregation" 리포의
`myproject.schemas.invoice_validation_aggregate` 로 이관되었다. 해당 데이터셋을
생성하는 transform이 그 리포로 옮겨졌기 때문이며, 정의를 한 곳에만 두기 위해
여기서는 삭제한다.
"""

import polars as pl
from transforms import expectations as E
from transforms.api import Check

from myproject.schemas._checks import check_label


class Invoice:
    SCHEMA = pl.Schema(
        {
            "invoice_pk": pl.Utf8,
            "invoice_id": pl.Utf8,
            "customer_id": pl.Utf8,
            "project": pl.List(pl.Utf8),
            "project_pk": pl.List(pl.Utf8),
            "invoice_date": pl.Date,
            "claim_count": pl.Int64,
            "labor_cost": pl.Float64,
            "part_cost": pl.Float64,
            "extra_cost": pl.Float64,
            "total_cost": pl.Float64,
            "currency_code": pl.Utf8,
            "exchange_rate_to_usd": pl.Float64,
            "labor_cost_usd": pl.Float64,
            "part_cost_usd": pl.Float64,
            "extra_cost_usd": pl.Float64,
            "total_cost_usd": pl.Float64,
            "claim_categories": pl.List(pl.Utf8),
            "title": pl.Utf8,
        }
    )

    PRIMARY_KEY = "invoice_pk"

    (
        invoice_pk,
        invoice_id,
        customer_id,
        project,
        project_pk,
        invoice_date,
        claim_count,
        labor_cost,
        part_cost,
        extra_cost,
        total_cost,
        currency_code,
        exchange_rate_to_usd,
        labor_cost_usd,
        part_cost_usd,
        extra_cost_usd,
        total_cost_usd,
        claim_categories,
        title,
    ) = SCHEMA.names()

    @classmethod
    def checks(cls, prefix: str = "") -> list[Check]:
        label = check_label(prefix)
        return [
            Check(E.primary_key(cls.PRIMARY_KEY), f"{label}Primary key", on_error="FAIL"),
            Check(E.schema().equals(cls.SCHEMA), f"{label}Schema", on_error="FAIL"),
        ]


class InvoiceProjectLink:
    """Bridge dataset linking Invoice to Project (N:M)."""

    SCHEMA = pl.Schema(
        {
            "invoice_pk": pl.Utf8,
            "project_pk": pl.Utf8,
        }
    )

    (
        invoice_pk,
        project_pk,
    ) = SCHEMA.names()

    @classmethod
    def checks(cls, prefix: str = "") -> list[Check]:
        label = check_label(prefix)
        return [
            Check(
                E.schema().equals(cls.SCHEMA),
                f"{label}InvoiceProjectLink Schema",
                on_error="FAIL",
            ),
        ]


class InvoiceClaimLink:
    """Bridge dataset linking Invoice to Warranty Claim (and Repair Event)."""

    SCHEMA = pl.Schema(
        {
            "invoice_pk": pl.Utf8,
            "claim_pk": pl.Utf8,
            "repair_event_pk": pl.Utf8,
        }
    )

    PRIMARY_KEY = "claim_pk"

    (
        invoice_pk,
        claim_pk,
        repair_event_pk,
    ) = SCHEMA.names()

    @classmethod
    def checks(cls, prefix: str = "") -> list[Check]:
        label = check_label(prefix)
        return [
            Check(
                E.primary_key(cls.PRIMARY_KEY),
                f"{label}Primary key on claim_pk",
                on_error="FAIL",
            ),
        ]
