from datetime import date

import polars as pl
import pytest

from myproject.datasets.vw.field_action.create_harmonized_table import (
    require_invoice_technical_fields,
)
from myproject.datasets.vw.field_action.create_invoice_table import (
    _build_invoice_outputs,
)
from myproject.schemas.invoice import Invoice, InvoiceClaimLink, InvoiceProjectLink

FILE_HASH = "a" * 64
FILE_GROUP = f"FILE-{FILE_HASH}"


def _claims(claim_ids: list[str], projects: list[str]) -> pl.DataFrame:
    count = len(claim_ids)
    return pl.DataFrame(
        {
            "claim_pk": claim_ids,
            "customer_id": ["VW_VW"] * count,
            "repair_event_pk": [f"RE-{value}" for value in claim_ids],
            "project": projects,
            "invoice_id": [None] * count,
            "invoice_date": [date(2026, 8, 4)] * count,
            "labor_cost_tf": [1.0] * count,
            "part_cost_tf": [2.0] * count,
            "extra_cost_tf": [3.0] * count,
            "total_cost_tf": [6.0] * count,
            "currency_code": ["EUR"] * count,
            "exchange_rate_to_usd": [1.08] * count,
            "labor_cost_usd_tf": [1.08] * count,
            "part_cost_usd_tf": [2.16] * count,
            "extra_cost_usd_tf": [3.24] * count,
            "total_cost_usd_tf": [6.48] * count,
            "claim_category": ["Action"] * count,
        },
        schema_overrides={"invoice_id": pl.Utf8},
    )


def _lookup(
    claim_ids: list[str], group_key: str, actual_invoice_id: str | None
) -> pl.DataFrame:
    count = len(claim_ids)
    return pl.DataFrame(
        {
            "claim_pk": claim_ids,
            "customer_id": ["VW_VW"] * count,
            "invoice_group_key": [group_key] * count,
            "_actual_invoice_id": [actual_invoice_id] * count,
        },
        schema_overrides={"_actual_invoice_id": pl.Utf8},
    )


def test_absent_provenance_columns_fail_atomically():
    source = pl.DataFrame({"invoice_id": ["B010"]})

    with pytest.raises(ValueError, match="source_file_id, invoice_group_key, invoice_id_source"):
        require_invoice_technical_fields(source.lazy())


def test_null_group_key_fails_instead_of_falling_back():
    source = pl.DataFrame(
        {
            "invoice_id": ["B010"],
            "source_file_id": ["opaque-source"],
            "invoice_group_key": [None],
            "invoice_id_source": ["source_report_metadata"],
        },
        schema_overrides={"invoice_group_key": pl.Utf8},
    )

    with pytest.raises(ValueError, match="missing_invoice_group_key=1"):
        require_invoice_technical_fields(source.lazy())


def test_valid_provenance_is_normalized_but_never_derived():
    source = pl.DataFrame(
        {
            "invoice_id": [" b 010 "],
            "source_file_id": [" opaque-source "],
            "invoice_group_key": [" ID-B010 "],
            "invoice_id_source": [" source_report_metadata "],
        }
    )

    actual = require_invoice_technical_fields(source.lazy()).collect()

    assert actual.to_dicts() == [
        {
            "invoice_id": "b 010",
            "source_file_id": "opaque-source",
            "invoice_group_key": "ID-B010",
            "invoice_id_source": "source_report_metadata",
        }
    ]


def test_raw_or_path_like_source_identity_cannot_leak_into_invoice_pk():
    with pytest.raises(ValueError, match="raw/path-like source identities are forbidden"):
        _build_invoice_outputs(
            _claims(["C-1"], ["MEB"]),
            _lookup(["C-1"], "FILE-/dropzone/report.csv", None),
        )


def test_claim_to_multiple_invoice_groups_fails_before_join():
    lookup = pl.concat(
        [
            _lookup(["C-1"], "ID-ACTUAL-1", "ACTUAL-1"),
            _lookup(["C-1"], "ID-ACTUAL-2", "ACTUAL-2"),
        ]
    )

    with pytest.raises(ValueError, match="exactly one invoice_group_key"):
        _build_invoice_outputs(_claims(["C-1"], ["MEB"]), lookup)


def test_group_with_multiple_normalized_actual_ids_fails():
    lookup = pl.concat(
        [
            _lookup(["C-1"], "ID-ACTUAL-1", "ACTUAL-1"),
            _lookup(["C-2"], "ID-ACTUAL-1", "OTHER-2"),
        ]
    )

    with pytest.raises(ValueError, match="invalid invoice_group_key"):
        _build_invoice_outputs(_claims(["C-1", "C-2"], ["MEB", "MEB"]), lookup)


def test_current_actual_id_pk_format_is_preserved_and_display_is_deterministic():
    claim_ids = ["C-1", "C-2", "C-3"]
    lookup = _lookup(claim_ids, "ID-ACTUAL-9", " actual-9 ")
    lookup = lookup.with_columns(
        pl.Series("_actual_invoice_id", ["actual-9", " ACTUAL-9 ", "actual-9"])
    )
    invoice, claim_link, project_link = _build_invoice_outputs(
        _claims(claim_ids, ["MEB", "EVO", "MEB"]), lookup
    )

    assert invoice.schema == Invoice.SCHEMA
    assert claim_link.schema == InvoiceClaimLink.SCHEMA
    assert project_link.schema == InvoiceProjectLink.SCHEMA
    assert invoice.height == 1
    assert invoice["invoice_pk"].item() == "VW_VW-ACTUAL-9-Action"
    assert invoice["invoice_id"].item() == "ACTUAL-9"
    assert invoice["claim_count"].item() == 3
    assert invoice["total_cost"].item() == 18.0
    assert invoice["project"].to_list() == [["EVO", "MEB"]]
    assert set(claim_link["claim_pk"].to_list()) == set(claim_ids)
    assert claim_link["invoice_pk"].n_unique() == 1
    assert project_link.sort("project_pk").to_dicts() == [
        {"invoice_pk": "VW_VW-ACTUAL-9-Action", "project_pk": "VW_VW-EVO"},
        {"invoice_pk": "VW_VW-ACTUAL-9-Action", "project_pk": "VW_VW-MEB"},
    ]


def test_nullable_id_uses_file_hash_key_and_links_all_claims():
    claim_ids = ["C-10", "C-11"]
    invoice, claim_link, project_link = _build_invoice_outputs(
        _claims(claim_ids, ["MEB", "MEB"]),
        _lookup(claim_ids, FILE_GROUP, None),
    )

    assert invoice["invoice_pk"].item() == f"VW_VW-{FILE_GROUP}-Action"
    assert invoice["invoice_id"].item() is None
    assert invoice["title"].item() == "VW FA Invoice"
    assert invoice["claim_count"].item() == 2
    assert claim_link.height == 2
    assert claim_link["claim_pk"].n_unique() == 2
    assert project_link.to_dicts() == [
        {"invoice_pk": f"VW_VW-{FILE_GROUP}-Action", "project_pk": "VW_VW-MEB"}
    ]
