import polars as pl
from transforms.api import Check
from transforms import expectations as E


class VehicleReport:
    SCHEMA = pl.Schema(
        {
            "vehicle_report_pk": pl.Utf8,
            "media_item_rid": pl.Utf8,
            "media_reference": pl.Utf8,
            "vin": pl.Utf8,
            "publication_date": pl.Date,
            "battery_serial_number": pl.Utf8,
            "part_number": pl.Utf8,
            "serial_number": pl.Utf8,
            "dtc_codes": pl.List(pl.Utf8),
            "mileage": pl.Float64,
            "mileage_type": pl.Utf8,
            "related_claim_pks": pl.List(pl.Utf8),
            "related_repair_event_pk": pl.Utf8,
        }
    )

    (
        vehicle_report_pk,
        media_item_rid,
        media_reference,
        vin,
        publication_date,
        battery_serial_number,
        part_number,
        serial_number,
        dtc_codes,
        mileage,
        mileage_type,
        related_claim_pks,
        related_repair_event_pk,
    ) = SCHEMA.names()

    @staticmethod
    def checks() -> list[Check]:
        return [
            Check(E.primary_key(VehicleReport.vehicle_report_pk), "Primary key", on_error="FAIL"),
            Check(E.col(VehicleReport.vin).non_null(), "VIN not null", on_error="FAIL"),
            Check(E.col(VehicleReport.publication_date).non_null(), "Publication date not null", on_error="WARN"),
        ]
