import polars as pl
from transforms.api import Check
from transforms import expectations as E

from myproject.schemas.warranty_claim import VALID_ISO_ALPHA2


class MasterTable:
    # Master table compatible with QMS system
    SCHEMA = pl.Schema(
        {
            "claim_id": pl.Utf8,
            "vin": pl.Utf8,
            "vehicle_name": pl.Utf8,
            "assembly_date": pl.Date,
            "warranty_start_date": pl.Date,
            "vehicle_received_date": pl.Date,
            "customer_id": pl.Utf8,
            "mileage": pl.Int64,
            "mileage_type": pl.Utf8,
            "repair_date": pl.Date,
            "occurrence_date": pl.Date,
            "received_date": pl.Date,
            "country_name": pl.Utf8,
            "country_ISO_alpha2": pl.Utf8,
            "market": pl.Utf8,
            "invoice_id": pl.Utf8,
            "invoice_date": pl.Date,
            "project": pl.Utf8,
            "part_number": pl.Utf8,
            "serial_number": pl.List(pl.Utf8),
            "dtc": pl.List(pl.Utf8),
            "voc": pl.Utf8,
            "comment": pl.Utf8,
            "city": pl.Utf8,
            "state": pl.Utf8,
        }
    )

    (
        claim_id,
        vin,
        vehicle_name,
        assembly_date,
        warranty_start_date,
        vehicle_received_date,
        customer_id,
        mileage,
        mileage_type,
        repair_date,
        occurrence_date,
        received_date,
        country_name,
        country_ISO_alpha2,
        market,
        invoice_id,
        invoice_date,
        project,
        part_number,
        serial_number,
        dtc,
        voc,
        comment,
        city,
        state,
    ) = SCHEMA.names()

    @staticmethod
    def checks(prefix: str = "") -> list[Check]:
        label = f"{prefix} - " if prefix else ""
        return [
            Check(E.schema().equals(MasterTable.SCHEMA), f"{label}Schema", on_error="FAIL"),
            Check(
                E.any(
                    E.col(MasterTable.country_ISO_alpha2).is_null(),
                    E.col(MasterTable.country_ISO_alpha2).is_in(*VALID_ISO_ALPHA2),
                ),
                f"{label}Country ISO alpha2 must be null or valid",
                on_error="WARN",
            ),
        ]
