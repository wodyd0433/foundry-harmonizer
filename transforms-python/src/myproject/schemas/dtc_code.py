import polars as pl
from transforms.api import Check
from transforms import expectations as E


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

    (
        code_short,
        code_long,
        description,
        ecu,
        failure_type,
    ) = SCHEMA.names()

    @staticmethod
    def checks(prefix: str = "") -> list[Check]:
        label = f"{prefix} - " if prefix else ""
        return [
            Check(E.primary_key(DtcCode.code_short), f"{label}Primary key", on_error="FAIL"),
            Check(E.schema().equals(DtcCode.SCHEMA), f"{label}Schema", on_error="FAIL"),
        ]
