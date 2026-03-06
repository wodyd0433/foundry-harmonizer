from typing import Optional
import polars as pl
from transforms.api import Check
from transforms import expectations as E


class ClaimLaborItem:
    SCHEMA = pl.Schema(
        {
            "claim_labor_item_id": pl.Utf8,
            "claim_id": pl.Utf8,
            "vin": pl.Utf8,
            "customer_id": pl.Utf8,
            "labor_code": pl.Utf8,
            "labor_description": pl.Utf8,
            "labor_hours": pl.Float64,
            "labor_cost": pl.Float64,
        }
    )

    (
        claim_labor_item_id,
        claim_id,
        vin,
        customer_id,
        labor_code,
        labor_description,
        labor_hours,
        labor_cost,
    ) = SCHEMA.names()

    @staticmethod
    def checks(expected_customer_id: Optional[str] = None) -> list[Check]:
        output = [
            Check(E.primary_key(ClaimLaborItem.claim_labor_item_id), "Primary key", on_error="FAIL"),
            Check(E.schema().equals(ClaimLaborItem.SCHEMA), "Schema", on_error="FAIL"),
        ]
        if expected_customer_id:
            output.append(
                Check(
                    E.col(ClaimLaborItem.customer_id).equals(expected_customer_id), "Verify Customer", on_error="FAIL"
                )
            )

        return output
