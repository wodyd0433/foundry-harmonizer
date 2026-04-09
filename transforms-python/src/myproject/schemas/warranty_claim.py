import polars as pl
from transforms.api import Check
from transforms import expectations as E


class WarrantyClaim:
    SCHEMA = pl.Schema(
        {
            "claim_pk": pl.Utf8,
            "claim_id": pl.Utf8,
            "vin": pl.Utf8,
            "customer_id": pl.Utf8,
            "repair_event_pk": pl.Utf8,
            "mileage": pl.Int64,
            "mileage_type": pl.Utf8,
            "repair_date": pl.Date,
            "occurrence_date": pl.Date,
            "received_date": pl.Date,
            "country": pl.Utf8,
            "market": pl.Utf8,
            "invoice_id": pl.Utf8,
            "invoice_date": pl.Date,
            "project": pl.Utf8,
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
            "serial_number": pl.List(pl.Utf8),
            "dtc": pl.List(pl.Utf8),
            "voc": pl.Utf8,
            "city": pl.Utf8,
            "state": pl.Utf8,
        }
    )

    (
        claim_pk,
        claim_id,
        vin,
        customer_id,
        repair_event_pk,
        mileage,
        mileage_type,
        repair_date,
        occurrence_date,
        received_date,
        country,
        market,
        invoice_id,
        invoice_date,
        project,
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
        serial_number,
        dtc,
        voc,
        city,
        state,
    ) = SCHEMA.names()

    @staticmethod
    def checks() -> list[Check]:
        return [
            Check(E.primary_key(WarrantyClaim.claim_pk), "Primary key", on_error="FAIL"),
            Check(E.schema().equals(WarrantyClaim.SCHEMA), "Schema", on_error="FAIL"),
        ]
