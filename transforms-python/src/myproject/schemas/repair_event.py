import polars as pl
from transforms.api import Check
from transforms import expectations as E


class RepairEvent:
    SCHEMA = pl.Schema(
        {
            "repair_event_pk": pl.Utf8,
            "vin": pl.Utf8,
            "customer_id": pl.Utf8,
            "event_date": pl.Date,
            "mileage": pl.Int64,
            "mileage_type": pl.Utf8,
            "claim_count": pl.Int64,
            "labor_cost": pl.Float64,
            "part_cost": pl.Float64,
            "total_cost": pl.Float64,
            "flag_count": pl.Int64,
            "warning_count": pl.Int64,
            "info_count": pl.Int64,
            "warning_status": pl.Utf8,
        }
    )

    (
        repair_event_pk,
        vin,
        customer_id,
        event_date,
        mileage,
        mileage_type,
        claim_count,
        labor_cost,
        part_cost,
        total_cost,
        flag_count,
        warning_count,
        info_count,
        warning_status,
    ) = SCHEMA.names()

    @staticmethod
    def checks() -> list[Check]:
        return [
            Check(E.primary_key(RepairEvent.repair_event_pk), "Primary key", on_error="FAIL"),
            Check(E.schema().equals(RepairEvent.SCHEMA), "Schema", on_error="FAIL"),
        ]
