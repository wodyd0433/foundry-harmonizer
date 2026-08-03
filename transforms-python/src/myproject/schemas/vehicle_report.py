"""Vehicle Report 데이터셋의 스키마와 검증 계약."""

import polars as pl
from transforms import expectations as E
from transforms.api import Check

from myproject.schemas._checks import check_label


class VehicleReport:
    SCHEMA = pl.Schema(
        {
            "vehicle_report_pk": pl.Utf8,
            "media_item_rid": pl.Utf8,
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

    # Schema for the ontology backing dataset (excludes media_item_rid)
    ONTOLOGY_SCHEMA = pl.Schema(
        {k: v for k, v in SCHEMA.items() if k != "media_item_rid"}
    )

    PRIMARY_KEY = "vehicle_report_pk"

    (
        vehicle_report_pk,
        media_item_rid,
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

    @classmethod
    def checks(cls, prefix: str = "") -> list[Check]:
        label = check_label(prefix)
        return [
            Check(E.primary_key(cls.PRIMARY_KEY), f"{label}Primary key", on_error="FAIL"),
            Check(E.col(cls.vin).non_null(), f"{label}VIN not null", on_error="FAIL"),
            Check(
                E.col(cls.publication_date).non_null(),
                f"{label}Publication date not null",
                on_error="WARN",
            ),
        ]
