import polars as pl
from transforms.api import Check
from transforms import expectations as E


class Invoice:
    SCHEMA = pl.Schema(
        {
            "invoice_pk": pl.Utf8,
            "invoice_id": pl.Utf8,
            "customer_id": pl.Utf8,
            "project": pl.Utf8,
            "project_pk": pl.Utf8,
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
            "title": pl.Utf8,
        }
    )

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
        title,
    ) = SCHEMA.names()

    @staticmethod
    def checks() -> list[Check]:
        return [
            Check(E.primary_key(Invoice.invoice_pk), "Primary key", on_error="FAIL"),
            Check(E.schema().equals(Invoice.SCHEMA), "Schema", on_error="FAIL"),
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

    (
        invoice_pk,
        claim_pk,
        repair_event_pk,
    ) = SCHEMA.names()

    @staticmethod
    def checks() -> list[Check]:
        return [
            Check(E.primary_key("claim_pk"), "Primary key on claim_pk", on_error="FAIL"),
        ]
