from typing import Optional
import polars as pl
from transforms.api import Check
from transforms import expectations as E


class Vehicle:
    SCHEMA = pl.Schema(
        {
            "vin": pl.Utf8,
            "model_year": pl.Utf8,
            "model": pl.Utf8,
            "body_model": pl.Utf8,
            "vehicle_line": pl.Utf8,
            "production_date": pl.Date,
            "warranty_start_date": pl.Date,
            "in_service_date": pl.Date,
            "sold_date": pl.Date,
            "ship_date": pl.Date,
            "country": pl.Utf8,
            "customer_id": pl.Utf8,
        }
    )

    (
        vin,
        model_year,
        model,
        body_model,
        vehicle_line,
        production_date,
        warranty_start_date,
        in_service_date,
        sold_date,
        ship_date,
        country,
        customer_id,
    ) = SCHEMA.names()

    @staticmethod
    def checks(expected_customer_id: Optional[str] = None) -> list[Check]:
        output = [
            Check(E.primary_key(Vehicle.vin), "Primary key", on_error="FAIL"),
            Check(E.schema().equals(Vehicle.SCHEMA), "Schema", on_error="FAIL"),
        ]
        if expected_customer_id:
            output.append(
                Check(E.col(Vehicle.customer_id).equals(expected_customer_id), "Verify Customer", on_error="FAIL")
            )

        return output
