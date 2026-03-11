import polars as pl
from transforms.api import Check
from transforms import expectations as E


class Vehicle:
    SCHEMA = pl.Schema(
        {
            "vin": pl.Utf8,
            "model_year": pl.Utf8,
            "model": pl.Utf8,
            "assembly_date": pl.Date,
            "warranty_start_date": pl.Date,
            "in_service_date": pl.Date,
            "sold_date": pl.Date,
            "ship_date": pl.Date,
        }
    )

    (
        vin,
        model_year,
        model,
        assembly_date,
        warranty_start_date,
        in_service_date,
        sold_date,
        ship_date,
    ) = SCHEMA.names()

    @staticmethod
    def checks() -> list[Check]:
        return [
            Check(E.primary_key(Vehicle.vin), "Primary key", on_error="FAIL"),
            Check(E.schema().equals(Vehicle.SCHEMA), "Schema", on_error="FAIL"),
        ]
