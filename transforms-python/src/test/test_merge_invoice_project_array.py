from datetime import date
from inspect import signature
from unittest.mock import MagicMock

import polars as pl

from myproject.datasets.merge.merge_invoice import compute
from myproject.datasets.merge.merge_invoice_claim_link import compute as merge_claim_links
from myproject.datasets.merge.merge_invoice_project_link import compute as merge_project_links
from myproject.schemas.invoice import Invoice


def _invoice_row(index: int) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "invoice_pk": [f"INV-{index}"],
            "invoice_id": [f"SOURCE-{index}"],
            "customer_id": ["SYNTH"],
            "project": [["A", "B"] if index == 0 else ["A"]],
            "project_pk": [["SYNTH-A", "SYNTH-B"] if index == 0 else ["SYNTH-A"]],
            "invoice_date": [date(2026, 1, 1)],
            "claim_count": [1],
            "labor_cost": [1.0],
            "part_cost": [2.0],
            "extra_cost": [3.0],
            "total_cost": [6.0],
            "currency_code": ["USD"],
            "exchange_rate_to_usd": [1.0],
            "labor_cost_usd": [1.0],
            "part_cost_usd": [2.0],
            "extra_cost_usd": [3.0],
            "total_cost_usd": [6.0],
            "claim_categories": [["Specific"]],
            "title": [f"Invoice {index}"],
        },
        schema_overrides={
            "project": pl.List(pl.Utf8),
            "project_pk": pl.List(pl.Utf8),
            "claim_categories": pl.List(pl.Utf8),
        },
    )


def test_merge_invoice_accepts_project_and_project_pk_arrays():
    output = MagicMock()
    inputs = []
    for index in range(14):
        input_mock = MagicMock()
        input_mock.polars.return_value = _invoice_row(index)
        inputs.append(input_mock)

    compute._compute_func(output, *inputs)

    actual = output.write_table.call_args.args[0]
    assert actual.schema == Invoice.SCHEMA
    assert actual.height == 14
    assert actual["invoice_pk"].n_unique() == 14
    assert actual["project"].dtype == pl.List(pl.Utf8)
    assert actual["project_pk"].dtype == pl.List(pl.Utf8)
    first = actual.filter(pl.col("invoice_pk") == "INV-0")
    assert first["project"].to_list() == [["A", "B"]]
    assert first["project_pk"].to_list() == [["SYNTH-A", "SYNTH-B"]]


def test_terminal_merge_functions_exclude_vw_fa_inputs():
    assert "vw_fa_dataset" not in signature(compute._compute_func).parameters
    assert "vw_fa_link" not in signature(merge_claim_links._compute_func).parameters
    assert "vw_fa_link" not in signature(merge_project_links._compute_func).parameters
