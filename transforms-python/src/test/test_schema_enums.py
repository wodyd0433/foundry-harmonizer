import hashlib
import json

from myproject.schemas.enums import (
    DEFAULT_MILEAGE_TYPE,
    ISO_ALPHA2_CODES,
    MILEAGE_TYPES,
    MILEAGE_TYPE_SET,
)


def test_iso_alpha2_codes_preserve_the_approved_baseline():
    assert isinstance(ISO_ALPHA2_CODES, tuple)
    assert len(ISO_ALPHA2_CODES) == 253
    assert len(set(ISO_ALPHA2_CODES)) == len(ISO_ALPHA2_CODES)

    digest = hashlib.sha256(
        json.dumps(ISO_ALPHA2_CODES, separators=(",", ":")).encode()
    ).hexdigest()
    assert digest == "006ac84279721a97872e2014edb3ab2d154926ef0283ca0aa3579b5b304a19eb"


def test_mileage_values_are_immutable_and_default_is_canonical():
    assert MILEAGE_TYPES == ("kilometer", "mile")
    assert isinstance(MILEAGE_TYPES, tuple)
    assert isinstance(MILEAGE_TYPE_SET, frozenset)
    assert MILEAGE_TYPE_SET == frozenset(MILEAGE_TYPES)
    assert DEFAULT_MILEAGE_TYPE == "kilometer"
    assert DEFAULT_MILEAGE_TYPE in MILEAGE_TYPE_SET
