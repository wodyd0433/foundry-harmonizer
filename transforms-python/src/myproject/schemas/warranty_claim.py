from typing import Optional
import polars as pl
from transforms.api import Check
from transforms import expectations as E


class WarrantyClaim:
    SCHEMA = pl.Schema(
        {
            "claim_id": pl.Utf8,
            "claim_number": pl.Utf8,
            "vin": pl.Utf8,
            "customer_id": pl.Utf8,
            "odometer_km": pl.Int64,
            "repair_date": pl.Date,
            "total_labor_cost": pl.Float64,
            "total_part_cost": pl.Float64,
            "total_expense": pl.Float64,
            "country": pl.Utf8,
        }
    )

    (
        claim_id,
        claim_number,
        vin,
        customer_id,
        odometer_km,
        repair_date,
        total_labor_cost,
        total_part_cost,
        total_expense,
        country,
    ) = SCHEMA.names()

    @staticmethod
    def checks(expected_customer_id: Optional[str] = None) -> list[Check]:
        output = [
            Check(E.primary_key(WarrantyClaim.claim_id), "Primary key", on_error="FAIL"),
            Check(E.schema().equals(WarrantyClaim.SCHEMA), "Schema", on_error="FAIL"),
        ]
        if expected_customer_id:
            output.append(
                Check(
                    E.col(WarrantyClaim.customer_id).equals(expected_customer_id), "Correct customer", on_error="FAIL"
                )
            )

        return output
