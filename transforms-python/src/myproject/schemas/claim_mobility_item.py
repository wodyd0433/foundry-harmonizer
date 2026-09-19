"""Mobility provided during a warranty repair: replacement vehicle, taxi, pickup.

Evidence for period and cost validation, not an additional cost ledger.
Amounts are pre-TF. PSA uses original days/cost only, never corrected values.
One row is a source mobility segment (PAG), claim summary (PSA), or LOP item
(FCA); it must not be interpreted as a physical mobility count across customers.
Evidence whose claim_pk has no matching warranty claim is excluded.
PK = claim_pk + '-MOBILITY-' + mobility_seq. Sequence is deterministic for a
fixed input, but inserting an earlier segment renumbers later rows; edits off.
"""
import polars as pl
from transforms import expectations as E
from transforms.api import Check


class ClaimMobilityItem:
    SCHEMA = pl.Schema({
        "claim_mobility_item_pk": pl.String,
        "claim_pk": pl.String,
        "repair_event_pk": pl.String,
        "vin": pl.String,
        "customer_id": pl.String,
        "project": pl.String,
        "mobility_seq": pl.Int64,
        "mobility_type": pl.String,
        "mobility_class": pl.String,
        "mobility_reason_code": pl.String,
        "mobility_reason_text": pl.String,
        "mobility_start_date": pl.Date,
        "mobility_end_date": pl.Date,
        "mobility_days": pl.Float64,
        "mobility_days_basis": pl.String,
        "mobility_cost": pl.Float64,
        "currency_code": pl.String,
        "exchange_rate_to_usd": pl.Float64,
        "mobility_cost_usd": pl.Float64,
        "daily_rate_usd": pl.Float64,
        "technical_factor": pl.Float64,
    })
    PRIMARY_KEY = "claim_mobility_item_pk"

    @classmethod
    def checks(cls):
        return [
            Check(E.primary_key(cls.PRIMARY_KEY), "Claim Mobility Item primary key", on_error="FAIL"),
            Check(E.schema().contains(cls.SCHEMA), "Claim Mobility Item schema", on_error="FAIL"),
            Check(E.col("claim_pk").non_null(), "Claim Mobility Item claim required", on_error="FAIL"),
            Check(E.col("mobility_type").non_null(), "Claim Mobility Item type required", on_error="FAIL"),
            Check(E.col("mobility_days_basis").non_null(), "Claim Mobility Item days basis required", on_error="FAIL"),
            Check(E.col("mobility_seq").gte(1), "Claim Mobility Item positive sequence", on_error="FAIL"),
        ]
