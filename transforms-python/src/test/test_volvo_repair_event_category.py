from datetime import date
from unittest.mock import MagicMock, patch

import polars as pl

from myproject.datasets.volvo.create_repair_event_table import compute


def _input_rows() -> pl.LazyFrame:
    categories = [
        ("SYNTH-SPECIFIC", date(2026, 1, 1), "Field Specific"),
        ("SYNTH-GENERAL", date(2026, 1, 2), "Field General"),
        ("SYNTH-MIXED", date(2026, 1, 3), "Field General"),
        ("SYNTH-MIXED", date(2026, 1, 3), "Field Specific"),
        ("SYNTH-NULL", date(2026, 1, 4), None),
        ("SYNTH-UNKNOWN", date(2026, 1, 5), "Action"),
        ("SYNTH-SEPARATE", date(2026, 1, 6), "Field Specific"),
        ("SYNTH-SEPARATE", date(2026, 1, 7), "Field General"),
    ]
    row_count = len(categories)
    return pl.DataFrame(
        {
            "vin": [row[0] for row in categories],
            "repair_date": [row[1] for row in categories],
            "claim_category": [row[2] for row in categories],
            "project": ["519H"] * row_count,
            "mileage": [1000] * row_count,
            "mileage_type": ["kilometer"] * row_count,
            "currency": ["USD"] * row_count,
            "labor_cost": [10.0] * row_count,
            "material_cost": [20.0] * row_count,
            "markup_cost": [3.0] * row_count,
            "handling_cost": [2.0] * row_count,
            "total_cost_source": [35.0] * row_count,
            "labor_cost_tf": [9.5] * row_count,
            "material_cost_tf": [19.0] * row_count,
            "markup_cost_tf": [2.85] * row_count,
            "handling_cost_tf": [1.9] * row_count,
            "total_cost_source_tf": [33.25] * row_count,
            "invoiceDate": [date(2026, 2, 1)] * row_count,
        }
    ).lazy()


@patch("myproject.datasets.volvo.create_repair_event_table.union_ev_phev")
def test_repair_event_category_uses_field_specific_precedence(mock_union_ev_phev):
    mock_union_ev_phev.return_value = _input_rows()
    output = MagicMock()

    compute._compute_func(output, MagicMock(), MagicMock())

    actual = output.write_table.call_args.args[0]
    actual_categories = {
        (row["vin"], row["repair_date"]): row["claim_category"]
        for row in actual.select("vin", "repair_date", "claim_category").to_dicts()
    }

    expected_categories = {
        ("SYNTH-SPECIFIC", date(2026, 1, 1)): "Field Specific",
        ("SYNTH-GENERAL", date(2026, 1, 2)): "Field General",
        ("SYNTH-MIXED", date(2026, 1, 3)): "Field Specific",
        ("SYNTH-NULL", date(2026, 1, 4)): "Field General",
        ("SYNTH-UNKNOWN", date(2026, 1, 5)): "Field General",
        ("SYNTH-SEPARATE", date(2026, 1, 6)): "Field Specific",
        ("SYNTH-SEPARATE", date(2026, 1, 7)): "Field General",
    }
    assert actual_categories == expected_categories, actual_categories
