from typing import Optional
import polars as pl
from transforms.api import Check
from transforms import expectations as E


class WarrantyClaim:
    SCHEMA = pl.Schema(
        {
            "claim_pk": pl.Utf8,
            "claim_id": pl.Utf8,
            "vin": pl.Utf8,
            "customer_id": pl.Utf8,
            "repair_event_pk": pl.Utf8,
            "mileage": pl.Int64,
            "mileage_type": pl.Utf8,
            "repair_date": pl.Date,
            "occurrence_date": pl.Date,
            "received_date": pl.Date,
            "country": pl.Utf8,
            "market": pl.Utf8,
            "invoice_id": pl.Utf8,
            "invoice_date": pl.Date,
            "project": pl.Utf8,
        }
    )

    (
        claim_pk,
        claim_id,
        vin,
        customer_id,
        repair_event_pk,
        mileage,
        mileage_type,
        repair_date,
        occurrence_date,
        received_date,
        country,
        market,
        invoice_id,
        invoice_date,
        project,
    ) = SCHEMA.names()

    @staticmethod
    def checks(expected_customer_id: Optional[str] = None) -> list[Check]:
        output = [
            Check(E.primary_key(WarrantyClaim.claim_pk), "Primary key", on_error="FAIL"),
            Check(E.schema().equals(WarrantyClaim.SCHEMA), "Schema", on_error="FAIL"),
        ]
        if expected_customer_id:
            output.append(
                Check(
                    E.col(WarrantyClaim.customer_id).equals(expected_customer_id), "Correct customer", on_error="FAIL"
                )
            )

        return output
