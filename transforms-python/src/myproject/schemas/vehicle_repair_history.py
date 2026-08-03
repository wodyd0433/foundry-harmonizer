"""Vehicle Repair History 데이터셋의 스키마와 검증 계약."""

import polars as pl
from transforms import expectations as E
from transforms.api import Check

from myproject.schemas._checks import check_label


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

    PRIMARY_KEY = "vehicle_repair_history_pk"

    (
        vehicle_repair_history_pk,
        vin,
        report_id,
        mileage,
        date,
        comment,
    ) = SCHEMA.names()

    @classmethod
    def checks(cls, prefix: str = "") -> list[Check]:
        label = check_label(prefix)
        return [
            Check(E.primary_key(cls.PRIMARY_KEY), f"{label}Primary key", on_error="FAIL"),
            Check(E.schema().equals(cls.SCHEMA), f"{label}Schema", on_error="FAIL"),
        ]
