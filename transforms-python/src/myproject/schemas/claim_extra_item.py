import polars as pl
from transforms.api import Check
from transforms import expectations as E


class ClaimExtraItem:
    SCHEMA = pl.Schema(
        {
            "claim_extra_item_pk": pl.Utf8,
            "claim_pk": pl.Utf8,
            "vin": pl.Utf8,
            "customer_id": pl.Utf8,
            "extra_code": pl.Utf8,
            "extra_description": pl.Utf8,
            "extra_cost": pl.Float64,
            "currency_code": pl.Utf8,
            "exchange_rate_to_usd": pl.Float64,
            "extra_cost_usd": pl.Float64,
            "paid_date": pl.Date,
            "technical_factor": pl.Float64,
            "extra_cost_tf": pl.Float64,
            "extra_cost_usd_tf": pl.Float64,
            "project": pl.Utf8,
            "component": pl.Utf8,
        }
    )

    (
        claim_extra_item_pk,
        claim_pk,
        vin,
        customer_id,
        extra_code,
        extra_description,
        extra_cost,
        currency_code,
        exchange_rate_to_usd,
        extra_cost_usd,
        paid_date,
        technical_factor,
        extra_cost_tf,
        extra_cost_usd_tf,
        project,
        component,
    ) = SCHEMA.names()

    @staticmethod
    def checks(prefix: str = "") -> list[Check]:
        label = f"{prefix} - " if prefix else ""
        return [
            Check(E.primary_key(ClaimExtraItem.claim_extra_item_pk), f"{label}Primary key", on_error="FAIL"),
            Check(E.schema().contains(ClaimExtraItem.SCHEMA), f"{label}Schema", on_error="FAIL"),
            Check(E.col(ClaimExtraItem.extra_code).non_null(), f"{label}extra_code not null", on_error="FAIL"),
        ]
