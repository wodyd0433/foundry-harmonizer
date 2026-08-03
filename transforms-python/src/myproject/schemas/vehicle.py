"""Vehicle 데이터셋의 스키마와 검증 계약."""

import polars as pl
from transforms import expectations as E
from transforms.api import Check

from myproject.schemas._checks import check_label


class Vehicle:
    SCHEMA = pl.Schema(
        {
            "vin": pl.Utf8,
            "model_year": pl.Utf8,
            "model": pl.Utf8,
            "assembly_date": pl.Date,
            "warranty_start_date": pl.Date,
            "sold_date": pl.Date,
            "customer_delivery_date": pl.Date,
            "customer_id": pl.Utf8,
            "project": pl.Utf8,
        }
    )

    PRIMARY_KEY = "vin"

    (
        vin,
        model_year,
        model,
        assembly_date,
        warranty_start_date,
        sold_date,
        customer_delivery_date,
        customer_id,
        project,
    ) = SCHEMA.names()

    @classmethod
    def checks(cls, prefix: str = "") -> list[Check]:
        label = check_label(prefix)
        return [
            Check(E.primary_key(cls.PRIMARY_KEY), f"{label}Primary key", on_error="FAIL"),
            Check(E.schema().equals(cls.SCHEMA), f"{label}Schema", on_error="FAIL"),
        ]
