from datetime import date
from unittest.mock import MagicMock, patch

import polars as pl

from myproject.datasets.volvo.create_vehicle_table import compute


def _vehicle_rows() -> pl.LazyFrame:
    return pl.DataFrame(
        {
            "vin": [
                "SYNTHETICX0000001",
                "SYNTHETICX0000001",
                "SYNTHETICM0000002",
            ],
            "model_year": [2022, 2021, 2025],
            "model_name": ["Model X", "Model X", "Model M"],
            "assembly_date": [date(2021, 1, 1), date(2021, 1, 1), date(2025, 1, 1)],
            "delivery_date": [date(2021, 2, 1), date(2021, 2, 1), date(2025, 2, 1)],
            "project": ["519H", "519H", "620D"],
        }
    ).lazy()


@patch("myproject.datasets.volvo.create_vehicle_table.union_ev_phev")
def test_vehicle_uses_minimum_upstream_model_year_per_vin(mock_union_ev_phev):
    mock_union_ev_phev.return_value = _vehicle_rows()
    output = MagicMock()

    compute._compute_func(output, MagicMock(), MagicMock())

    actual = output.write_table.call_args.args[0].sort("vin")
    assert actual.select("vin", "model_year").to_dicts() == [
        {"vin": "SYNTHETICM0000002", "model_year": "2025"},
        {"vin": "SYNTHETICX0000001", "model_year": "2021"},
    ]
