"""DTC 데이터셋의 스키마와 검증 계약."""

import polars as pl
from transforms import expectations as E
from transforms.api import Check

from myproject.schemas._checks import check_label


class Dtc:
    SCHEMA = pl.Schema(
        {
            "dtc_pk": pl.Utf8,
            "claim_pk": pl.Utf8,
            "vin": pl.Utf8,
            "claim_id": pl.Utf8,
            "dtc": pl.Utf8,
            "ecu": pl.Utf8,
            "description": pl.Utf8,
        }
    )

    PRIMARY_KEY = "dtc_pk"

    (
        dtc_pk,
        claim_pk,
        vin,
        claim_id,
        dtc,
        ecu,
        description,
    ) = SCHEMA.names()

    @classmethod
    def checks(cls, prefix: str = "") -> list[Check]:
        label = check_label(prefix)
        return [
            Check(E.primary_key(cls.PRIMARY_KEY), f"{label}Primary key", on_error="FAIL"),
            Check(E.schema().equals(cls.SCHEMA), f"{label}Schema", on_error="FAIL"),
        ]
