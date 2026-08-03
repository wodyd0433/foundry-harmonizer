"""Claim Labor Item 데이터셋의 스키마와 검증 계약."""

import polars as pl
from transforms import expectations as E
from transforms.api import Check

from myproject.schemas._checks import check_label


class ClaimLaborItem:
    SCHEMA = pl.Schema(
        {
            "claim_labor_item_pk": pl.Utf8,
            "claim_pk": pl.Utf8,
            "vin": pl.Utf8,
            "customer_id": pl.Utf8,
            "labor_code": pl.Utf8,
            "labor_description": pl.Utf8,
            "labor_hours": pl.Float64,
            "labor_cost": pl.Float64,
            "cost_per_hour": pl.Float64,
            "currency_code": pl.Utf8,
            "exchange_rate_to_usd": pl.Float64,
            "labor_cost_usd": pl.Float64,
            "paid_date": pl.Date,
            "technical_factor": pl.Float64,
            "labor_cost_tf": pl.Float64,
            "labor_cost_usd_tf": pl.Float64,
            "project": pl.Utf8,
            "component": pl.Utf8,
            "source_invoice_id": pl.Utf8,
            "source_file_name": pl.Utf8,
        }
    )

    REQUIRED_SCHEMA = pl.Schema(
        {k: v for k, v in SCHEMA.items() if k not in ("source_invoice_id", "source_file_name")}
    )

    PRIMARY_KEY = "claim_labor_item_pk"

    (
        claim_labor_item_pk,
        claim_pk,
        vin,
        customer_id,
        labor_code,
        labor_description,
        labor_hours,
        labor_cost,
        cost_per_hour,
        currency_code,
        exchange_rate_to_usd,
        labor_cost_usd,
        paid_date,
        technical_factor,
        labor_cost_tf,
        labor_cost_usd_tf,
        project,
        component,
        source_invoice_id,
        source_file_name,
    ) = SCHEMA.names()

    @classmethod
    def checks(cls, prefix: str = "") -> list[Check]:
        label = check_label(prefix)
        return [
            Check(E.primary_key(cls.PRIMARY_KEY), f"{label}Primary key", on_error="FAIL"),
            Check(E.schema().contains(cls.REQUIRED_SCHEMA), f"{label}Schema", on_error="FAIL"),
            Check(E.col(cls.labor_code).non_null(), f"{label}labor_code not null", on_error="FAIL"),
        ]
