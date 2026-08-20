import datetime as dt

import polars as pl

from myproject.datasets.gm.create_warranty_table import (
    _general_repair_event_pk,
    _with_e101a_occurrence_date_fallback,
)


def test_bolt_and_vitm_general_event_key_uses_job_card_date() -> None:
    source = pl.DataFrame(
        {
            "vin": ["1G1FW6S09N4129372"],
            "job_card_date": [dt.date(2026, 4, 16)],
            "repair_date": [None],
        },
        schema_overrides={"repair_date": pl.Date},
    )

    result = source.select(_general_repair_event_pk().alias("repair_event_pk"))

    assert result.item() == "GM-1G1FW6S09N4129372-2026-04-16-General"


def test_e101a_uses_job_card_date_when_qdap_occurrence_date_is_null() -> None:
    source = pl.DataFrame(
        {
            "job_card_date": [dt.date(2024, 12, 3)],
            "occurrence_date": [None],
        },
        schema_overrides={"occurrence_date": pl.Date},
    )

    result = _with_e101a_occurrence_date_fallback(source)

    assert result["occurrence_date"].item() == dt.date(2024, 12, 3)


def test_e101a_preserves_qdap_occurrence_date_when_present() -> None:
    source = pl.DataFrame(
        {
            "job_card_date": [dt.date(2024, 12, 3)],
            "occurrence_date": [dt.date(2024, 12, 5)],
        }
    )

    result = _with_e101a_occurrence_date_fallback(source)

    assert result["occurrence_date"].item() == dt.date(2024, 12, 5)
