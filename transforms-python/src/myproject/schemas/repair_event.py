import polars as pl
from transforms.api import Check
from transforms import expectations as E


class RepairEvent:
    SCHEMA = pl.Schema(
        {
            "repair_event_pk": pl.Utf8,
            "vin": pl.Utf8,
            "customer_id": pl.Utf8,
            "project": pl.Utf8,
            "received_date": pl.Date,
            "repair_date": pl.Date,
            "mileage": pl.Int64,
            "mileage_type": pl.Utf8,
            "claim_count": pl.Int64,
            "labor_cost": pl.Float64,
            "part_cost": pl.Float64,
            "extra_cost": pl.Float64,
            "total_cost": pl.Float64,
            "latest_invoice_date": pl.Date,
        }
    )

    (
        repair_event_pk,
        vin,
        customer_id,
        project,
        received_date,
        repair_date,
        mileage,
        mileage_type,
        claim_count,
        labor_cost,
        part_cost,
        extra_cost,
        total_cost,
        latest_invoice_date,
    ) = SCHEMA.names()

    @staticmethod
    def checks() -> list[Check]:
        return [
            Check(E.primary_key(RepairEvent.repair_event_pk), "Primary key", on_error="FAIL"),
            Check(E.schema().equals(RepairEvent.SCHEMA), "Schema", on_error="FAIL"),
        ]
