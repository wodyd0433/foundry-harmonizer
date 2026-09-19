"""Rental evidence for PAG, PSA and FCA (not an additional cost ledger).

Amounts are pre-TF. PSA uses original days/cost only, never corrected values.
One row is a source rental segment (PAG), claim summary (PSA), or LOP item
(FCA); it must not be interpreted as a physical rental count across customers.
Evidence whose claim_pk has no matching warranty claim is excluded.
PK = claim_pk + '-RENTAL-' + rental_seq. Sequence is deterministic for a fixed
input, but inserting an earlier segment renumbers later rows; edits are disabled.
"""
import polars as pl
from transforms import expectations as E
from transforms.api import Check


class Rental:
    SCHEMA = pl.Schema({
        "rental_pk": pl.String,
        "claim_pk": pl.String,
        "repair_event_pk": pl.String,
        "vin": pl.String,
        "customer_id": pl.String,
        "project": pl.String,
        "rental_seq": pl.Int64,
        "rental_type": pl.String,
        "rental_class": pl.String,
        "rental_reason_code": pl.String,
        "rental_reason_text": pl.String,
        "rental_start_date": pl.Date,
        "rental_end_date": pl.Date,
        "rental_days": pl.Float64,
        "rental_days_basis": pl.String,
        "rental_cost": pl.Float64,
        "currency_code": pl.String,
        "exchange_rate_to_usd": pl.Float64,
        "rental_cost_usd": pl.Float64,
        "daily_rate_usd": pl.Float64,
        "technical_factor": pl.Float64,
    })
    PRIMARY_KEY = "rental_pk"

    @classmethod
    def checks(cls):
        return [
            Check(E.primary_key(cls.PRIMARY_KEY), "Rental primary key", on_error="FAIL"),
            Check(E.schema().contains(cls.SCHEMA), "Rental schema", on_error="FAIL"),
            Check(E.col("claim_pk").non_null(), "Rental claim required", on_error="FAIL"),
            Check(E.col("rental_type").non_null(), "Rental type required", on_error="FAIL"),
            Check(E.col("rental_days_basis").non_null(), "Rental days basis required", on_error="FAIL"),
            Check(E.col("rental_seq").gte(1), "Rental positive sequence", on_error="FAIL"),
        ]
