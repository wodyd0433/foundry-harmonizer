from datetime import date

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from myproject.common.mobility import finish_mobility_items
from myproject.datasets.pag.create_claim_mobility_item import build_mobility_items as pag_items
from myproject.datasets.psa.create_claim_mobility_item import build_mobility_items as psa_items
from myproject.datasets.fca.create_claim_mobility_item import build_mobility_items as fca_items
from myproject.schemas.claim_mobility_item import ClaimMobilityItem


def claims(customer, pk):
    return pl.DataFrame({"claim_pk": [pk], "repair_event_pk": ["repair-1"], "vin": ["VIN"],
        "customer_id": [customer], "project": ["PROJECT"],
        "received_date": [date(2026, 1, 1)], "repair_date": [date(2026, 1, 6)]})


def test_psa_original_not_corrected():
    df = pl.DataFrame({"vin": ["VIN"], "claim_id": ["1"], "claim_type": ["General"],
        "project": ["PROJECT"], "courtesy_cost": [100.0], "nb_days_courtesy_veh": ["4"],
        "applicable_tf": ["0.75"], "accounting_date": ["2026-01-05"],
        "corrected_courtesy_cost": [1.0], "corrected_nb_days_courtesy_veh": ["1"]})
    fx = pl.DataFrame({"date": [date(2026, 1, 4)], "EUR_USD": [1.2]})
    result = psa_items(df, claims("PSA", "PSA-VIN-1-General"), fx)
    row = result.row(0, named=True)
    assert result.schema == ClaimMobilityItem.SCHEMA
    assert row["claim_mobility_item_pk"] == "PSA-VIN-1-General-MOBILITY-1"
    assert row["mobility_days"] == 4
    assert row["mobility_cost"] == 100
    assert row["daily_rate_usd"] == 30
    assert row["technical_factor"] == 0.75
    assert row["mobility_start_date"] is None
    assert psa_items(df, claims("PSA", "PSA-OTHER-9-General"), fx).is_empty()
    invalid = df.with_columns(pl.lit("not-a-number").alias("nb_days_courtesy_veh"))
    missing = psa_items(invalid, claims("PSA", "PSA-VIN-1-General"), fx).row(0, named=True)
    assert missing["mobility_days"] is None
    assert missing["mobility_days_basis"] == "UNKNOWN"
    assert missing["daily_rate_usd"] is None
    with pytest.raises(ValueError, match="Conflicting"):
        psa_items(pl.concat([df, df.with_columns(pl.lit(200.0).alias("courtesy_cost"))]), claims("PSA", "PSA-VIN-1-General"), fx)


def test_pag_segments_and_taxi():
    df = pl.DataFrame({"vin": ["VIN"] * 3, "claimNo": ["1"] * 3, "debit_note_number": ["D"] * 3,
        "jobId": ["J"] * 3, "voucherNo": ["V"] * 3,
        "customerMobilityType": ["CUSTOMER_MOBILITY_TYPE_PLUS", "CUSTOMER_MOBILITY_TYPE_NORMAL", "CUSTOMER_MOBILITY_TYPE_VOUCHER"],
        "customerMobilityTypeVoucher": [None, None, "VOUCHER_TYPE_TAXI"],
        "entry_handOverDate": ["2026-01-06T15:00:00", "2026-01-01T10:00:00", None],
        "entry_returnDate": ["2026-01-10T15:00:00", "2026-01-06T10:00:00", None],
        "entry_reason": ["CUSTOMER_MOBILITY_REASON_OTHER"] * 3, "description": ["reason"] * 3})
    result = pag_items(df, claims("PAG", "PAG-VIN-1-D"))
    assert result["mobility_seq"].to_list() == [1, 2, 3]
    assert result["claim_mobility_item_pk"].to_list() == [f"PAG-VIN-1-D-MOBILITY-{i}" for i in (1, 2, 3)]
    assert result["mobility_days"].to_list() == [5.0, 4.0, None]
    assert result["mobility_class"].to_list() == ["NORMAL", "PLUS", None]
    assert result["mobility_cost"].null_count() == 3
    assert result["mobility_days_basis"].to_list() == ["ACTUAL_PERIOD", "ACTUAL_PERIOD", "UNKNOWN"]
    assert_frame_equal(result, pag_items(df.reverse(), claims("PAG", "PAG-VIN-1-D")))
    assert pag_items(df, claims("PAG", "PAG-VIN-9-D")).is_empty()


def test_fca_proxy_zero_and_reversal():
    df = pl.DataFrame({"claim_extra_item_pk": ["b", "a", "c"], "claim_pk": ["FCA-1"] * 3,
        "vin": ["VIN"] * 3, "project": ["PROJECT"] * 3,
        "extra_code": ["95400142", "85LOAN00", "95420043"], "extra_cost": [-100.0, 0.0, 20.0],
        "currency_code": ["USD"] * 3, "exchange_rate_to_usd": [1.0] * 3, "technical_factor": [0.5] * 3})
    result = fca_items(df, claims("FCA", "FCA-1"))
    assert result.height == 3
    assert fca_items(df, claims("FCA", "FCA-9")).is_empty()
    assert result["mobility_start_date"].null_count() == 3
    assert result.filter(pl.col("mobility_type") == "TAXI")["mobility_days"][0] is None
    assert result.filter(pl.col("mobility_cost") < 0)["mobility_cost_usd"][0] == -100
    assert result.filter(pl.col("mobility_type") == "REPLACEMENT_VEHICLE")["mobility_days"].to_list() == [5.0, 5.0]


def test_invalid_and_zero_days_no_daily_rate():
    result = finish_mobility_items(pl.DataFrame({"claim_pk": ["PAG-a", "PAG-b"], "customer_id": ["PAG"] * 2,
        "mobility_type": ["REPLACEMENT_VEHICLE"] * 2, "mobility_days_basis": ["ACTUAL_PERIOD"] * 2,
        "mobility_days": [-1.0, 0.0], "mobility_cost": [10.0, 10.0], "exchange_rate_to_usd": [1.0, 1.0]}))
    assert result["mobility_days"].to_list() == [None, 0.0]
    assert result["daily_rate_usd"].null_count() == 2
