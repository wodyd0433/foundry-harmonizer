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
            "sold_date": pl.Date,
            "customer_delivery_date": pl.Date,
            "customer_id": pl.Utf8,
            "project": pl.Utf8,
        }
    )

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

    @staticmethod
    def checks(prefix: str = "") -> list[Check]:
        label = f"{prefix} - " if prefix else ""
        return [
            Check(E.primary_key(Vehicle.vin), f"{label}Primary key", on_error="FAIL"),
            Check(E.schema().equals(Vehicle.SCHEMA), f"{label}Schema", on_error="FAIL"),
        ]
