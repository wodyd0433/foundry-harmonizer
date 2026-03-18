from typing import Optional
import polars as pl
from transforms.api import Check
from transforms import expectations as E


class ClaimPartItem:
    SCHEMA = pl.Schema(
        {
            "claim_part_item_pk": pl.Utf8,
            "claim_pk": pl.Utf8,
            "vin": pl.Utf8,
            "customer_id": pl.Utf8,
            "part_number": pl.Utf8,
            "part_description": pl.Utf8,
            "quantity": pl.Int64,
            "part_cost": pl.Float64,
            "paid_date": pl.Date,
        }
    )

    (
        claim_part_item_pk,
        claim_pk,
        vin,
        customer_id,
        part_number,
        part_description,
        quantity,
        part_cost,
        paid_date,
    ) = SCHEMA.names()

    @staticmethod
    def checks(expected_customer_id: Optional[str] = None) -> list[Check]:
        output = [
            Check(E.primary_key(ClaimPartItem.claim_part_item_pk), "Primary key", on_error="FAIL"),
            Check(E.schema().equals(ClaimPartItem.SCHEMA), "Schema", on_error="FAIL"),
        ]
        if expected_customer_id:
            output.append(
                Check(
                    E.col(ClaimPartItem.customer_id).equals(expected_customer_id), "Correct customer", on_error="FAIL"
                )
            )

        return output
