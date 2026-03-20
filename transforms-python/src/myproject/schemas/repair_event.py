from typing import Optional
import polars as pl
from transforms.api import Check
from transforms import expectations as E


class RepairEvent:
    SCHEMA = pl.Schema(
        {
            "repair_event_pk": pl.Utf8,
            "vin": pl.Utf8,
            "customer_id": pl.Utf8,
            "event_date": pl.Date,
            "claim_count": pl.Int64,
        }
    )

    (
        repair_event_pk,
        vin,
        customer_id,
        event_date,
        claim_count,
    ) = SCHEMA.names()

    @staticmethod
    def checks(expected_customer_id: Optional[str] = None) -> list[Check]:
        output = [
            Check(E.primary_key(RepairEvent.repair_event_pk), "Primary key", on_error="FAIL"),
            Check(E.schema().equals(RepairEvent.SCHEMA), "Schema", on_error="FAIL"),
        ]
        if expected_customer_id:
            output.append(
                Check(
                    E.col(RepairEvent.customer_id).equals(expected_customer_id), "Correct customer", on_error="FAIL"
                )
            )

        return output
