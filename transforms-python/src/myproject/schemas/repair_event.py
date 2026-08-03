"""Repair Event 데이터셋의 스키마와 검증 계약."""

import polars as pl
from transforms import expectations as E
from transforms.api import Check

from myproject.schemas._checks import check_label


class RepairEvent:
    SCHEMA = pl.Schema(
        {
            "repair_event_pk": pl.Utf8,
            "vin": pl.Utf8,
            "customer_id": pl.Utf8,
            "claim_category": pl.Utf8,
            "project": pl.Utf8,
            "project_pk": pl.Utf8,
            "received_date": pl.Date,
            "repair_date": pl.Date,
            "mileage": pl.Int64,
            "mileage_type": pl.Utf8,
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
            "labor_cost_tf": pl.Float64,
            "part_cost_tf": pl.Float64,
            "extra_cost_tf": pl.Float64,
            "total_cost_tf": pl.Float64,
            "labor_cost_usd_tf": pl.Float64,
            "part_cost_usd_tf": pl.Float64,
            "extra_cost_usd_tf": pl.Float64,
            "total_cost_usd_tf": pl.Float64,
            "latest_invoice_date": pl.Date,
            "title": pl.Utf8,
        }
    )

    PRIMARY_KEY = "repair_event_pk"

    (
        repair_event_pk,
        vin,
        customer_id,
        claim_category,
        project,
        project_pk,
        received_date,
        repair_date,
        mileage,
        mileage_type,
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
        labor_cost_tf,
        part_cost_tf,
        extra_cost_tf,
        total_cost_tf,
        labor_cost_usd_tf,
        part_cost_usd_tf,
        extra_cost_usd_tf,
        total_cost_usd_tf,
        latest_invoice_date,
        title,
    ) = SCHEMA.names()

    @classmethod
    def checks(cls, prefix: str = "") -> list[Check]:
        label = check_label(prefix)
        return [
            Check(E.primary_key(cls.PRIMARY_KEY), f"{label}Primary key", on_error="FAIL"),
            Check(E.schema().contains(cls.SCHEMA), f"{label}Schema", on_error="FAIL"),
        ]
