"""DTC 코드 데이터셋의 스키마와 검증 계약."""

import polars as pl
from transforms import expectations as E
from transforms.api import Check

from myproject.schemas._checks import check_label


class DtcCode:
    SCHEMA = pl.Schema(
        {
            "code_short": pl.Utf8,
            "code_long": pl.Utf8,
            "description": pl.Utf8,
            "ecu": pl.Utf8,
            "failure_type": pl.Utf8,
        }
    )

    PRIMARY_KEY = "code_short"

    (
        code_short,
        code_long,
        description,
        ecu,
        failure_type,
    ) = SCHEMA.names()

    @classmethod
    def checks(cls, prefix: str = "") -> list[Check]:
        label = check_label(prefix)
        return [
            Check(E.primary_key(cls.PRIMARY_KEY), f"{label}Primary key", on_error="FAIL"),
            Check(E.schema().equals(cls.SCHEMA), f"{label}Schema", on_error="FAIL"),
        ]
