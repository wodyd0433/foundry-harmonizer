import polars as pl
from transforms.api import Check
from transforms import expectations as E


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

    (
        dtc_pk,
        claim_pk,
        vin,
        claim_id,
        dtc,
        ecu,
        description,
    ) = SCHEMA.names()

    @staticmethod
    def checks() -> list[Check]:
        return [
            Check(E.primary_key(Dtc.dtc_pk), "Primary key", on_error="FAIL"),
            Check(E.schema().equals(Dtc.SCHEMA), "Schema", on_error="FAIL"),
        ]
