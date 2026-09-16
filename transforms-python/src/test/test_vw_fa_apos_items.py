"""Synthetic compatibility tests for VW Field Action APOS metadata.

All identifiers and amounts below are invented test values. No protected production VIN,
claim, customer, invoice, or financial data is copied into these fixtures.
"""
from datetime import date

import polars as pl
from polars.testing import assert_frame_equal
import pytest

from myproject.datasets.vw.field_action import _constants as C
from myproject.datasets.vw.field_action.create_harmonized_table import (
    build_harmonized,
)
from myproject.datasets.vw.field_action.create_labor_item_table import (
    CAMPAIGN_CODE,
    SOURCE_LABOR_CODE,
    SOURCE_LABOR_DESCRIPTION,
    build_labor_items,
)
from myproject.datasets.vw.field_action.create_part_item_table import build_part_items
from myproject.schemas.claim_labor_item import ClaimLaborItem
from myproject.schemas.claim_part_item import ClaimPartItem

_SYNTHETIC_VIN = "T" * 17
_REPAIR_DATE = date(2025, 1, 2)
_FILE_GROUP = "FILE-" + ("0" * 64)
_APOS_A = "A/12-X"
_APOS_B = "B-34"
_APOS_A_DESCRIPTION = "Synthetic APOS alpha"
_APOS_B_DESCRIPTION = "Synthetic APOS beta"
_OLD_LABOR_COLUMNS = ClaimLaborItem.REQUIRED_SCHEMA.names()
_OLD_PART_COLUMNS = ClaimPartItem.REQUIRED_SCHEMA.names()


def _combined_row(**overrides) -> dict:
    row = {
        "claim_key": "TEST-CLAIM-A",
        "vin": _SYNTHETIC_VIN,
        "model": "TEST-MODEL",
        "production_date": date(2024, 1, 1),
        "warranty_start_date": date(2024, 1, 3),
        "repair_date": _REPAIR_DATE,
        "duration_in_days": 365,
        "used_car_warranty": 0,
        "mileage": 100,
        "tpi": None,
        "kdnr": "93SJ",
        "defect_type": None,
        "demounted_part": "TEST-REMOVED-MODULE",
        "mounted_part": "TEST-MODULE",
        "part_qty": 1,
        "country_code": "TST",
        "country_ISO_alpha2": "TS",
        "country_name": "Test Country",
        "dealer_number": "TEST-DEALER",
        "tf": 100.0,
        "part_cost": 0.0,
        "labor_cost": 20.0,
        "extra_cost": 0.0,
        "total_cost": 20.0,
        "labor_hour": 2.0,
        "data_source": "SYNTHETIC_93SJ",
        "is_dealership": True,
        "claim_group_key": "TEST-GROUP-A",
        "brand": "VW",
        "invoice_date_override": None,
        "invoice_id": None,
        "source_file_id": "TEST-SOURCE-FILE",
        "invoice_group_key": _FILE_GROUP,
        "invoice_id_source": "absent",
        "campaign_code": "93SJ",
        "labor_code": _APOS_A,
        "labor_description": _APOS_A_DESCRIPTION,
    }
    row.update(overrides)
    return row


def _module_master() -> pl.LazyFrame:
    return pl.DataFrame(
        {
            "module_pn": ["TEST-MODULE", "TEST-REMOVED-MODULE"],
            "pjt": ["TEST-PROJECT", "TEST-PROJECT"],
        }
    ).lazy()


def _negotiated_tf_master() -> pl.LazyFrame:
    return pl.DataFrame(
        {
            "brand": ["*"],
            "project": ["*"],
            "category": ["Action"],
            "warranty_year_bucket": ["1-2"],
            "negotiated_tf": [0.6],
        }
    ).lazy()


def _harmonized(rows: list[dict]) -> pl.DataFrame:
    combined = pl.DataFrame(
        rows,
        schema_overrides={
            "demounted_part": pl.Utf8,
            "mounted_part": pl.Utf8,
            "labor_code": pl.Utf8,
            "labor_description": pl.Utf8,
        },
    )
    return build_harmonized(combined.lazy(), _module_master()).collect()


def _labor_source_rows() -> list[dict]:
    exact_duplicate = _combined_row()
    return [
        _combined_row(
            claim_key="A-PART-ONLY",
            mounted_part="TEST-MODULE",
            part_qty=1,
            part_cost=10.0,
            labor_cost=0.0,
            total_cost=10.0,
            labor_hour=0.0,
            labor_code=None,
            labor_description=None,
        ),
        _combined_row(
            claim_key="B-BLANK-LABOR",
            labor_code="   ",
            labor_description="Synthetic text without an APOS code",
        ),
        exact_duplicate,
        dict(exact_duplicate),
        _combined_row(
            labor_code=_APOS_B,
            labor_description=_APOS_B_DESCRIPTION,
            labor_cost=5.0,
            total_cost=5.0,
            labor_hour=1.0,
        ),
    ]


def _deployed_labor_items(vw_harmonized: pl.LazyFrame) -> pl.DataFrame:
    """Frozen reference for the deployed main-branch labor-item implementation."""
    fx = pl.lit(C.DEFAULT_EXCHANGE_RATE_TO_USD)
    enriched = (
        C.apply_project_mapping(
            C.add_pk_columns(vw_harmonized),
            _module_master(),
        )
        .filter(pl.col("vin").is_not_null() & pl.col("repair_date").is_not_null())
        .with_columns(
            C.claim_pk_expr().alias("_claim_pk"),
            C.line_seq_pk_expr().alias("_line_pk"),
            (pl.col("tf").cast(pl.Float64).abs() / 100.0).alias("_tf_decimal"),
            pl.col("project").alias("_project"),
            pl.when(pl.col("labor_hour") > 0)
            .then(pl.col("labor_cost_tf100") / pl.col("labor_hour"))
            .otherwise(None)
            .alias("_cost_per_hour"),
        )
    )
    return C.add_negotiated_effective_tf(
        enriched, _negotiated_tf_master()
    ).select(
        (pl.col("_line_pk") + pl.lit("-LABOR")).alias(
            ClaimLaborItem.claim_labor_item_pk
        ),
        pl.col("_claim_pk").alias(ClaimLaborItem.claim_pk),
        pl.col("vin").alias(ClaimLaborItem.vin),
        pl.col("customer_id").alias(ClaimLaborItem.customer_id),
        pl.lit(C.LABOR_CODE).alias(ClaimLaborItem.labor_code),
        pl.lit(None, dtype=pl.Utf8).alias(ClaimLaborItem.labor_description),
        pl.col("labor_hour").alias(ClaimLaborItem.labor_hours),
        pl.col("labor_cost_tf100").alias(ClaimLaborItem.labor_cost),
        pl.col("_cost_per_hour").alias(ClaimLaborItem.cost_per_hour),
        pl.lit(C.DEFAULT_CURRENCY).alias(ClaimLaborItem.currency_code),
        fx.alias(ClaimLaborItem.exchange_rate_to_usd),
        (pl.col("labor_cost_tf100") * fx).alias(ClaimLaborItem.labor_cost_usd),
        pl.lit(None, dtype=pl.Date).alias(ClaimLaborItem.paid_date),
        pl.col("_effective_tf").alias(ClaimLaborItem.technical_factor),
        (pl.col("labor_cost_tf100") * pl.col("_effective_tf")).alias(
            ClaimLaborItem.labor_cost_tf
        ),
        (pl.col("labor_cost_tf100") * pl.col("_effective_tf") * fx).alias(
            ClaimLaborItem.labor_cost_usd_tf
        ),
        pl.col("_project").alias(ClaimLaborItem.project),
        pl.lit(C.COMPONENT).alias(ClaimLaborItem.component),
    ).collect()


def _build_labor(rows: list[dict]) -> pl.DataFrame:
    return build_labor_items(
        _harmonized(rows).lazy(),
        _module_master(),
        _negotiated_tf_master(),
    ).collect()


def _deployed_part_items(vw_harmonized: pl.LazyFrame) -> pl.DataFrame:
    """Frozen reference for deployed part rows, keys, and cost calculations."""
    fx = pl.lit(C.DEFAULT_EXCHANGE_RATE_TO_USD)
    enriched = (
        C.apply_project_mapping(
            C.add_pk_columns(vw_harmonized),
            _module_master(),
        )
        .filter(
            pl.col("vin").is_not_null()
            & pl.col("repair_date").is_not_null()
            & pl.col("mounted_part").is_not_null()
        )
        .with_columns(
            C.claim_pk_expr().alias("_claim_pk"),
            C.line_seq_pk_expr().alias("_line_pk"),
            (pl.col("tf").cast(pl.Float64).abs() / 100.0).alias("_tf_decimal"),
            pl.col("project").alias("_project"),
        )
    )
    return C.add_negotiated_effective_tf(
        enriched, _negotiated_tf_master()
    ).select(
        (pl.col("_line_pk") + pl.lit("-PART")).alias(
            ClaimPartItem.claim_part_item_pk
        ),
        pl.col("_claim_pk").alias(ClaimPartItem.claim_pk),
        pl.col("vin").alias(ClaimPartItem.vin),
        pl.col("customer_id").alias(ClaimPartItem.customer_id),
        pl.col("mounted_part").alias(ClaimPartItem.part_number),
        pl.lit(None, dtype=pl.Utf8).alias(ClaimPartItem.part_description),
        pl.col("part_qty").alias(ClaimPartItem.quantity),
        pl.col("part_cost_tf100").alias(ClaimPartItem.part_cost),
        pl.lit(C.DEFAULT_CURRENCY).alias(ClaimPartItem.currency_code),
        fx.alias(ClaimPartItem.exchange_rate_to_usd),
        (pl.col("part_cost_tf100") * fx).alias(ClaimPartItem.part_cost_usd),
        pl.lit(None, dtype=pl.Date).alias(ClaimPartItem.paid_date),
        pl.col("_effective_tf").alias(ClaimPartItem.technical_factor),
        (pl.col("part_cost_tf100") * pl.col("_effective_tf")).alias(
            ClaimPartItem.part_cost_tf
        ),
        (pl.col("part_cost_tf100") * pl.col("_effective_tf") * fx).alias(
            ClaimPartItem.part_cost_usd_tf
        ),
        pl.col("_project").alias(ClaimPartItem.project),
        pl.lit(C.COMPONENT).alias(ClaimPartItem.component),
    ).collect()


def test_harmonized_preserves_exact_additive_apos_contract():
    source = _combined_row(
        campaign_code=" 93SJ ",
        labor_code="  A/12-X  ",
        labor_description="  Source wording and punctuation: A/B.  ",
    )

    actual = _harmonized([source]).row(0, named=True)

    assert actual["campaign_code"] == source["campaign_code"]
    assert actual["labor_code"] == source["labor_code"]
    assert actual["labor_description"] == source["labor_description"]


def test_harmonized_rejects_a_pre_apos_upstream_schema():
    source = pl.DataFrame([_combined_row()]).drop(
        "campaign_code", "labor_code", "labor_description"
    )

    with pytest.raises(ValueError, match="APOS contract.*campaign_code"):
        build_harmonized(source.lazy(), _module_master())


def test_labor_rows_pks_parents_and_all_existing_payload_match_deployed():
    harmonized = _harmonized(_labor_source_rows())
    expected = _deployed_labor_items(harmonized.lazy())
    actual = build_labor_items(
        harmonized.lazy(), _module_master(), _negotiated_tf_master()
    ).collect()

    # Exact row order and every pre-existing column follow the deployed implementation.
    assert_frame_equal(
        actual.select(_OLD_LABOR_COLUMNS),
        expected,
        check_row_order=True,
        check_column_order=True,
    )
    assert actual.height == expected.height == 5
    assert set(actual[ClaimLaborItem.claim_labor_item_pk]) == set(
        expected[ClaimLaborItem.claim_labor_item_pk]
    )
    assert actual[ClaimLaborItem.claim_labor_item_pk].n_unique() == actual.height
    assert actual[ClaimLaborItem.claim_pk].to_list() == expected[
        ClaimLaborItem.claim_pk
    ].to_list()
    assert actual[ClaimLaborItem.labor_code].to_list() == [C.LABOR_CODE] * 5
    assert actual[ClaimLaborItem.labor_description].null_count() == 5


def test_labor_pk_and_row_order_behavior_follows_deployed_for_input_orders():
    rows = _labor_source_rows()
    for ordered_rows in (rows, list(reversed(rows))):
        harmonized = _harmonized(ordered_rows)
        expected = _deployed_labor_items(harmonized.lazy())
        actual = build_labor_items(
            harmonized.lazy(), _module_master(), _negotiated_tf_master()
        ).collect()

        assert_frame_equal(
            actual.select(_OLD_LABOR_COLUMNS),
            expected,
            check_row_order=True,
            check_column_order=True,
        )


def test_only_nonblank_apos_rows_receive_additive_source_labor_metadata():
    actual = _build_labor(_labor_source_rows())

    assert actual.columns == _OLD_LABOR_COLUMNS + [
        CAMPAIGN_CODE,
        SOURCE_LABOR_CODE,
        SOURCE_LABOR_DESCRIPTION,
    ]
    apos = actual.filter(pl.col(SOURCE_LABOR_CODE).is_not_null())
    non_apos = actual.filter(pl.col(SOURCE_LABOR_CODE).is_null())

    assert apos.height == 3
    assert non_apos.height == 2
    assert set(apos[SOURCE_LABOR_CODE].to_list()) == {_APOS_A, _APOS_B}
    assert set(apos[SOURCE_LABOR_DESCRIPTION].to_list()) == {
        _APOS_A_DESCRIPTION,
        _APOS_B_DESCRIPTION,
    }
    assert non_apos[SOURCE_LABOR_DESCRIPTION].null_count() == non_apos.height
    assert actual[CAMPAIGN_CODE].to_list() == ["93SJ"] * actual.height


def test_part_count_pk_cost_and_all_existing_payload_match_deployed():
    rows = [
        _combined_row(
            claim_key="A-PART",
            mounted_part="TEST-MODULE",
            demounted_part="TEST-REMOVED-MODULE",
            part_qty=2,
            part_cost=10.0,
            labor_cost=0.0,
            total_cost=10.0,
            labor_hour=0.0,
            labor_code=None,
            labor_description=None,
        ),
        _combined_row(
            claim_key="Z-LABOR-ONLY",
            mounted_part=None,
            demounted_part=None,
            part_qty=None,
            part_cost=0.0,
            labor_code=_APOS_B,
            labor_description=_APOS_B_DESCRIPTION,
        ),
    ]
    harmonized = _harmonized(rows)
    expected = _deployed_part_items(harmonized.lazy())
    actual = build_part_items(
        harmonized.lazy(), _module_master(), _negotiated_tf_master()
    ).collect()

    assert_frame_equal(
        actual.select(_OLD_PART_COLUMNS),
        expected,
        check_row_order=True,
        check_column_order=True,
    )
    assert actual.height == expected.height == 1
    row = actual.row(0, named=True)
    assert row[ClaimPartItem.claim_part_item_pk] == (
        f"VW_VW-{_SYNTHETIC_VIN}-{_REPAIR_DATE.isoformat()}-1-Action-PART"
    )
    assert row[ClaimPartItem.claim_pk] == (
        f"VW_VW-{_SYNTHETIC_VIN}-{_REPAIR_DATE.isoformat()}-A-PART-Action"
    )
    assert row[ClaimPartItem.part_number] == "TEST-MODULE"
    assert row[ClaimPartItem.quantity] == 2
    assert row[ClaimPartItem.part_cost] == 10.0
    assert row[ClaimPartItem.part_cost_usd] == 10.8
    assert row[ClaimPartItem.technical_factor] == 0.6
    assert row[ClaimPartItem.part_cost_tf] == 6.0
    assert row[ClaimPartItem.part_cost_usd_tf] == 6.48
    assert row[ClaimPartItem.project] == "TEST-PROJECT"
    assert row[ClaimPartItem.component] == "Module"
    assert row[CAMPAIGN_CODE] == "93SJ"
