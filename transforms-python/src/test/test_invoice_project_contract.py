from datetime import date
from pathlib import Path
from unittest.mock import MagicMock

import polars as pl

from myproject.datasets.bmw.create_invoice_table import _build_invoice
from myproject.datasets.vw.create_invoice_table import compute as compute_vw_invoice
from myproject.datasets.vw.field_action.create_invoice_table import compute as compute_vw_fa_invoice
from myproject.schemas.invoice import Invoice, InvoiceProjectLink


CREATE_INVOICE_FILES = [
    "audi_general/create_invoice_table.py",
    "bmw/create_invoice_table.py",
    "fca/create_invoice_table.py",
    "fca_gsw/create_invoice_table.py",
    "ford/create_invoice_table.py",
    "gm/create_invoice_table.py",
    "hkmc/create_invoice_table.py",
    "jlr/create_invoice_table.py",
    "pag/create_invoice_table.py",
    "psa/create_invoice_table.py",
    "rsa/create_invoice_table.py",
    "volvo/create_invoice_table.py",
    "vw/create_invoice_table.py",
    "vw/field_action/create_invoice_table.py",
    "vw/vw_fg/create_invoice.py",
]


def test_invoice_schema_uses_project_and_project_pk_arrays():
    assert Invoice.SCHEMA[Invoice.project] == pl.List(pl.Utf8)
    assert Invoice.SCHEMA[Invoice.project_pk] == pl.List(pl.Utf8)


def test_invoice_project_link_contract_is_unchanged():
    assert InvoiceProjectLink.SCHEMA == pl.Schema(
        {"invoice_pk": pl.Utf8, "project_pk": pl.Utf8}
    )


def test_every_create_invoice_emits_invoice_project_pk_array():
    datasets_root = Path(__file__).parents[1] / "myproject" / "datasets"
    missing = []
    for relative_path in CREATE_INVOICE_FILES:
        source = (datasets_root / relative_path).read_text()
        if "Invoice.project_pk" not in source:
            missing.append(relative_path)
    assert missing == []


def test_unique_sorted_project_array_semantics():
    actual = (
        pl.DataFrame(
            {
                "invoice_pk": ["INV-1", "INV-1", "INV-1", "INV-1", "INV-2"],
                "project": ["B", "A", "B", None, None],
            }
        )
        .group_by("invoice_pk")
        .agg(pl.col("project").drop_nulls().unique().sort())
        .sort("invoice_pk")
    )
    assert actual["project"].to_list() == [["A", "B"], []]


def test_singleton_invoice_keeps_project_link_and_emits_project_array():
    claims = pl.DataFrame(
        {
            "invoice_date": [date(2026, 1, 1)],
            "invoice_id": ["SYNTH-INV"],
            "project": ["A"],
            "claim_pk": ["SYNTH-CLAIM"],
            "repair_event_pk": ["SYNTH-RE"],
            "labor_cost_tf": [1.0],
            "part_cost_tf": [2.0],
            "extra_cost_tf": [3.0],
            "total_cost_tf": [6.0],
            "currency_code": ["USD"],
            "exchange_rate_to_usd": [1.0],
            "labor_cost_usd_tf": [1.0],
            "part_cost_usd_tf": [2.0],
            "extra_cost_usd_tf": [3.0],
            "total_cost_usd_tf": [6.0],
            "claim_category": ["Specific"],
        }
    )

    invoice, claim_link, project_link = _build_invoice(claims)

    assert invoice["project"].to_list() == [["A"]]
    assert invoice["project_pk"].to_list() == [["BMW-A"]]
    assert claim_link.select("invoice_pk", "claim_pk", "repair_event_pk").height == 1
    assert project_link.select("invoice_pk", "project_pk").to_dicts() == [
        {"invoice_pk": "BMW-A-2026-01-01-SYNTH-INV", "project_pk": "BMW-A"}
    ]


def test_multi_project_invoice_collects_unique_sorted_projects_and_keeps_links():
    claims = pl.DataFrame(
        {
            "invoice_id": ["SYNTH-INV"] * 3,
            "project": ["B", "A", "B"],
            "customer_id": ["VW_VW"] * 3,
            "invoice_date": [None, None, None],
            "claim_pk": ["SYNTH-C1", "SYNTH-C2", "SYNTH-C3"],
            "repair_event_pk": ["SYNTH-R1", "SYNTH-R2", "SYNTH-R3"],
            "labor_cost_tf": [1.0, 1.0, 1.0],
            "part_cost_tf": [2.0, 2.0, 2.0],
            "extra_cost_tf": [3.0, 3.0, 3.0],
            "total_cost_tf": [6.0, 6.0, 6.0],
            "currency_code": ["USD"] * 3,
            "exchange_rate_to_usd": [1.0] * 3,
            "labor_cost_usd_tf": [1.0, 1.0, 1.0],
            "part_cost_usd_tf": [2.0, 2.0, 2.0],
            "extra_cost_usd_tf": [3.0, 3.0, 3.0],
            "total_cost_usd_tf": [6.0, 6.0, 6.0],
            "claim_category": ["Action"] * 3,
        },
        schema_overrides={"invoice_date": pl.Date},
    )
    source = MagicMock()
    source.polars.return_value = claims
    invoice_output = MagicMock()
    claim_link_output = MagicMock()
    project_link_output = MagicMock()

    compute_vw_fa_invoice._compute_func(
        invoice_output, claim_link_output, project_link_output, source
    )

    invoice = invoice_output.write_table.call_args.args[0]
    project_link = project_link_output.write_table.call_args.args[0].sort("project_pk")
    claim_link = claim_link_output.write_table.call_args.args[0]
    assert invoice["project"].to_list() == [["A", "B"]]
    assert invoice["project_pk"].to_list() == [["VW_VW-A", "VW_VW-B"]]
    assert project_link["project_pk"].to_list() == ["VW_VW-A", "VW_VW-B"]
    assert claim_link.height == 3


def test_vw_singleton_invoice_title_uses_scalar_project_value():
    claims = pl.DataFrame(
        {
            "invoice_id": ["SYNTH-INV"],
            "project": ["A"],
            "customer_id": ["VW_VW"],
            "invoice_date": [date(2026, 1, 1)],
            "claim_category": ["Specific"],
            "claim_pk": ["SYNTH-C1"],
            "repair_event_pk": ["SYNTH-R1"],
            "labor_cost_tf": [1.0],
            "part_cost_tf": [2.0],
            "extra_cost_tf": [3.0],
            "total_cost_tf": [6.0],
            "currency_code": ["USD"],
            "exchange_rate_to_usd": [1.0],
            "labor_cost_usd_tf": [1.0],
            "part_cost_usd_tf": [2.0],
            "extra_cost_usd_tf": [3.0],
            "total_cost_usd_tf": [6.0],
        }
    )
    source = MagicMock()
    source.polars.return_value = claims
    invoice_output = MagicMock()

    compute_vw_invoice._compute_func(
        invoice_output, MagicMock(), MagicMock(), source
    )

    invoice = invoice_output.write_table.call_args.args[0]
    assert invoice["project"].to_list() == [["A"]]
    assert invoice["project_pk"].to_list() == [["VW_VW-A"]]
    assert invoice["title"].to_list() == ["VW Invoice A 2026-01-01"]
