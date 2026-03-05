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
            "technical_factor": pl.Float64,
            "total_labor_cost": pl.Float64,
            "total_part_cost": pl.Float64,
            "narrative": pl.Utf8,
            "country": pl.Utf8,
            "total_expense": pl.Float64,
            "total_cost_after_tf": pl.Float64,
        }
    )

    (
        claim_id,
        claim_number,
        vin,
        customer_id,
        odometer_km,
        repair_date,
        technical_factor,
        total_labor_cost,
        total_part_cost,
        narrative,
        country,
        total_expense,
        total_cost_after_tf,
    ) = SCHEMA.names()

    @staticmethod
    def checks(expected_customer_id: str) -> list:
        return [
            Check(E.primary_key(WarrantyClaim.claim_id), "Primary key", on_error="FAIL"),
            Check(E.schema().equals(WarrantyClaim.SCHEMA), "Schema", on_error="FAIL"),
            Check(E.col(WarrantyClaim.customer_id).equals(expected_customer_id), "Correct customer", on_error="FAIL"),
        ]
