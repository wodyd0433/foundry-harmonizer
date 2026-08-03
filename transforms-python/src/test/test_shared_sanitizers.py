import math

import polars as pl
import pytest

from myproject.datasets import shared as shared_module
from myproject.datasets.shared import (
    MILEAGE_TYPE_MAP,
    prepare_country_lookup,
    sanitize_mileage_type,
    sanitize_nan,
)
from myproject.schemas.enums import DEFAULT_MILEAGE_TYPE, MILEAGE_TYPE_SET


def test_shared_module_uses_the_canonical_mileage_definitions():
    assert not hasattr(shared_module, "VALID_MILEAGE_TYPES")
    assert shared_module.MILEAGE_TYPE_SET is MILEAGE_TYPE_SET
    assert shared_module.DEFAULT_MILEAGE_TYPE == DEFAULT_MILEAGE_TYPE


def test_mileage_alias_targets_are_canonical():
    assert set(MILEAGE_TYPE_MAP.values()) <= MILEAGE_TYPE_SET


def test_sanitize_mileage_type_normalizes_aliases_defaults_and_canonical_values():
    source = pl.DataFrame(
        {
            "mileage_type": [
                None,
                "",
                " M ",
                "K",
                "km",
                "kilometers",
                "mls",
                "miles",
                "mile",
                "kilometer",
            ]
        }
    )

    actual = sanitize_mileage_type(source)["mileage_type"].to_list()

    assert actual == [
        DEFAULT_MILEAGE_TYPE,
        DEFAULT_MILEAGE_TYPE,
        "mile",
        "kilometer",
        "kilometer",
        "kilometer",
        "mile",
        "mile",
        "mile",
        "kilometer",
    ]


def test_sanitize_mileage_type_rejects_unknown_values_with_evidence():
    source = pl.DataFrame({"mileage_type": ["league"]})

    with pytest.raises(ValueError, match="league"):
        sanitize_mileage_type(source)


def test_sanitize_mileage_type_preserves_dataframe_without_target_column():
    source = pl.DataFrame({"vin": ["VIN-1"]})

    assert sanitize_mileage_type(source).equals(source)


def test_sanitize_nan_only_replaces_float_nan_values():
    source = pl.DataFrame(
        {
            "amount": [1.0, math.nan],
            "count": [1, 2],
            "label": ["a", "b"],
        }
    )

    actual = sanitize_nan(source)

    assert actual["amount"].to_list() == [1.0, None]
    assert actual["count"].to_list() == [1, 2]
    assert actual["label"].to_list() == ["a", "b"]


def test_prepare_country_lookup_deduplicates_identical_names():
    source = pl.DataFrame(
        {
            "iso_alpha2": [" kr ", "KR"],
            "country_name_en_QMS": ["Korea", "Korea"],
        }
    )

    actual = prepare_country_lookup(source)

    assert actual.to_dicts() == [
        {"country_ISO_alpha2": "KR", "country_name": "Korea"}
    ]


def test_prepare_country_lookup_rejects_conflicting_names():
    source = pl.DataFrame(
        {
            "iso_alpha2": ["KR", "KR"],
            "country_name_en_QMS": ["Korea", "Republic of Korea"],
        }
    )

    with pytest.raises(ValueError, match="KR"):
        prepare_country_lookup(source)
