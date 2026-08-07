"""Master Table 데이터셋의 스키마와 검증 계약."""

import polars as pl
from transforms import expectations as E
from transforms.api import Check

from myproject.schemas._checks import check_label, nullable_is_in
from myproject.schemas.enums import ISO_ALPHA2_CODES


def _insert_voc_code_before_voc(schema: pl.Schema) -> pl.Schema:
    columns = []
    for name, dtype in schema.items():
        if name == "voc":
            columns.append(("voc_code", pl.Utf8))
        columns.append((name, dtype))
    return pl.Schema(columns)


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
    VOLVO_SCHEMA = _insert_voc_code_before_voc(SCHEMA)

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
    voc_code = "voc_code"

    @classmethod
    def checks(
        cls,
        prefix: str = "",
        *,
        schema: pl.Schema | None = None,
    ) -> list[Check]:
        label = check_label(prefix)
        expected_schema = cls.SCHEMA if schema is None else schema
        return [
            Check(E.schema().equals(expected_schema), f"{label}Schema", on_error="FAIL"),
            Check(
                nullable_is_in(cls.country_ISO_alpha2, ISO_ALPHA2_CODES),
                f"{label}Country ISO alpha2 must be null or valid",
                on_error="WARN",
            ),
        ]
