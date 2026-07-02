import polars as pl
from transforms.api import Check
from transforms import expectations as E


class VehicleRepairHistory:
    SCHEMA = pl.Schema(
        {
            "vehicle_repair_history_pk": pl.Utf8,
            "vin": pl.Utf8,
            "report_id": pl.Utf8,
            "mileage": pl.Int64,
            "date": pl.Date,
            "comment": pl.Utf8,
        }
    )

    (
        vehicle_repair_history_pk,
        vin,
        report_id,
        mileage,
        date,
        comment,
    ) = SCHEMA.names()

    @staticmethod
    def checks(prefix: str = "") -> list[Check]:
        label = f"{prefix} - " if prefix else ""
        return [
            Check(E.primary_key(VehicleRepairHistory.vehicle_repair_history_pk), f"{label}Primary key", on_error="FAIL"),
            Check(E.schema().equals(VehicleRepairHistory.SCHEMA), f"{label}Schema", on_error="FAIL"),
        ]
