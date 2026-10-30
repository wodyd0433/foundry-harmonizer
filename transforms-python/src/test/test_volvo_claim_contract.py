from datetime import date
from unittest.mock import MagicMock, patch

import polars as pl

from myproject.datasets.volvo._pk import volvo_claim_pk_expr
from myproject.datasets.volvo._union_ev_phev import union_ev_phev
from myproject.datasets.volvo.create_attachment_table import compute as attachment_compute
from myproject.datasets.volvo.create_dtc_table import compute as dtc_compute
from myproject.datasets.volvo.create_extra_item_table import compute as extra_compute
from myproject.datasets.volvo.create_invoice_table import compute as invoice_compute
from myproject.datasets.volvo.create_labor_item_table import compute as labor_compute
from myproject.datasets.volvo.create_master_table import compute as master_compute
from myproject.datasets.volvo.create_part_item_table import compute as part_compute
from myproject.datasets.volvo.create_warranty_table import compute as warranty_compute
from myproject.datasets.merge.merge_warranty_claim import compute as merge_warranty_compute
from myproject.schemas.warranty_claim import WarrantyClaim


class _LazyInput:
    def __init__(self, df: pl.DataFrame):
        self._df = df

    def polars(self, *, lazy: bool = False):
        assert lazy is True
        return self._df.lazy()


def _ev_input() -> _LazyInput:
    return _LazyInput(
        pl.DataFrame(
            {
                "vin": ["SYNTH-EV-VIN"],
                "chassis_number": ["SYNTH-EV-CHASSIS"],
                "failing_part": ["EV-FAIL-PART"],
                "failing_part_desc": ["EV failing part"],
                "mfg_site": ["SYNTH-SITE"],
                "module_id": [["SYNTH-MODULE"]],
                "location_in_bat": [["SYNTH-LOCATION"]],
                "cell_measurements": ["SYNTH-MEASUREMENT"],
                "number_of_modules": [1],
                "media_item_rid_aeki": ["SYNTH-EV-MEDIA"],
                "media_reference_aeki": ["SYNTH-EV-REFERENCE"],
                "filename_aeki": ["synthetic-ev.csv"],
                "module_id_cleaned": [["SYNTH-SERIAL-EV"]],
                "total_cost_aeki": [35.0],
                "labor_cost": [10.0],
                "material_cost": [20.0],
                "markup_cost": [3.0],
                "handling_cost": [2.0],
                "tf": [0.5],
                "repair_date": [date(2026, 1, 1)],
            }
        )
    )


def _phev_input(*, include_null_vin: bool = False) -> _LazyInput:
    vins = ["SYNTH-PHEV-VIN"]
    chassis_numbers = ["SYNTH-PHEV-CHASSIS"]
    fitted_parts = ["PHEV-FITTED-PART"]
    fitted_part_descs = ["PHEV fitted part"]
    if include_null_vin:
        vins.append(None)
        chassis_numbers.append("SYNTH-FALLBACK-ONLY-CHASSIS")
        fitted_parts.append("PHEV-FITTED-PART-2")
        fitted_part_descs.append("PHEV fitted part 2")

    row_count = len(vins)
    return _LazyInput(
        pl.DataFrame(
            {
                "vin": vins,
                "chassis_number": chassis_numbers,
                "failing_part": ["PHEV-FAIL-PART"] * row_count,
                "failing_part_desc": ["PHEV failing part"] * row_count,
                "fitted_part": fitted_parts,
                "fitted_part_desc": fitted_part_descs,
                "dtc_becm": ["SYNTH-DTC"] * row_count,
                "fitted_part_qty": [1.0] * row_count,
                "media_item_rid_spec": ["SYNTH-PHEV-MEDIA"] * row_count,
                "media_reference_spec": ["SYNTH-PHEV-REFERENCE"] * row_count,
                "filename_spec": ["synthetic-phev.csv"] * row_count,
                "total_cost_spec": [35.0] * row_count,
                "material_cost_spec": [20.0] * row_count,
                "labor_cost_spec": [10.0] * row_count,
                "serial_number": ["SYNTH-SERIAL-PHEV"] * row_count,
                "labor_cost": [10.0] * row_count,
                "material_cost": [20.0] * row_count,
                "markup_cost": [3.0] * row_count,
                "handling_cost": [2.0] * row_count,
                "tf": [0.5] * row_count,
                "repair_date": [date(2026, 1, 2)] * row_count,
            }
        )
    )


def test_union_uses_source_specific_part_key_and_description():
    actual = union_ev_phev(_ev_input(), _phev_input()).select(
        "source", "part_key", "part_desc"
    ).collect().sort("source")

    assert actual.to_dicts() == [
        {
            "source": "EV",
            "part_key": "EV-FAIL-PART",
            "part_desc": "EV failing part",
        },
        {
            "source": "PHEV",
            "part_key": "PHEV-FITTED-PART",
            "part_desc": "PHEV fitted part",
        },
    ]


def test_union_preserves_upstream_null_vin_without_chassis_number_fallback():
    actual = union_ev_phev(
        _ev_input(), _phev_input(include_null_vin=True)
    ).select("vin").collect()

    assert actual.get_column("vin").to_list() == [
        "SYNTH-EV-VIN",
        "SYNTH-PHEV-VIN",
        None,
    ]


def test_claim_pk_fails_closed_for_null_part_key_and_serializes_null_project():
    actual = pl.DataFrame(
        {
            "vin": ["SYNTH-VIN", "SYNTH-VIN"],
            "claim_number": ["SYNTH-CLAIM", "SYNTH-CLAIM"],
            "period": ["2601", "2601"],
            "project": ["SYNTH-PROJECT", None],
            "part_key": [None, "PART-A"],
        }
    ).select(volvo_claim_pk_expr().alias("claim_pk"))

    assert actual.get_column("claim_pk").to_list() == [
        None,
        "VOLVO-SYNTH-VIN-SYNTH-CLAIM-2601--PART-A",
    ]


def _part_grain_rows() -> pl.LazyFrame:
    return pl.DataFrame(
        {
            "vin": ["SYNTH-VIN"] * 3,
            "claim_number": ["SYNTH-CLAIM"] * 3,
            "period": ["2601"] * 3,
            "project": ["SYNTH-PROJECT"] * 3,
            "source": ["EV"] * 3,
            "part_key": ["PART-A", "PART-A", "PART-B"],
            "part_desc": ["Part A", "Part A", "Part B"],
            "failing_part": ["PART-A", "PART-A", "PART-B"],
            "failing_part_desc": ["Part A", "Part A", "Part B"],
            "fitted_part": [None, None, None],
            "fitted_part_desc": [None, None, None],
            "repair_date": [date(2026, 1, 10)] * 3,
            "model_name": ["Synthetic Model"] * 3,
            "assembly_date": [date(2025, 1, 1)] * 3,
            "delivery_date": [date(2025, 2, 1)] * 3,
            "customer_complaint": ["Synthetic complaint"] * 3,
            "mileage": [1000] * 3,
            "mileage_type": ["kilometer"] * 3,
            "country_name": ["Synthetic Country"] * 3,
            "country_ISO_alpha2": ["US"] * 3,
            "market": ["Synthetic Market"] * 3,
            "supplier_code": ["27556"] * 3,
            "supplier_site": ["OC"] * 3,
            "invoice_seg": ["SYNTH-SEGMENT"] * 3,
            "document_number": ["SYNTH-DOCUMENT"] * 3,
            "invoiceDate": [date(2026, 2, 1)] * 3,
            "currency": ["USD"] * 3,
            "filename_invoice": ["synthetic-invoice.pdf"] * 3,
            "media_item_rid_invoice": ["SYNTH-INVOICE-MEDIA"] * 3,
            "media_reference_invoice": ["SYNTH-INVOICE-REFERENCE"] * 3,
            "media_item_rid_source": ["SYNTH-SOURCE-MEDIA"] * 3,
            "media_reference_source": ["SYNTH-SOURCE-REFERENCE"] * 3,
            "filename_source": ["synthetic-source.csv"] * 3,
            "claim_category": ["Field General", "Field General", "Field Specific"],
            "voc_code": ["VOCAUT001", "VOCAUT001", "VOCAUT007"],
            "voc": [
                "[Common] Low Voltage (Cell Deviation)",
                "[Common] Low Voltage (Cell Deviation)",
                "[Common] Safety Diagnostics (Others)",
            ],
            "dtc_code": [["SYNTH-DTC-A"], ["SYNTH-DTC-A"], ["SYNTH-DTC-B"]],
            "dtc": [["Synthetic DTC A"], ["Synthetic DTC A"], ["Synthetic DTC B"]],
            "quantity": [1.0, 2.0, 1.0],
            "labor_hour": [1.0, 2.0, 3.0],
            "labor_cost": [10.0, 20.0, 30.0],
            "material_cost": [100.0, 200.0, 300.0],
            "markup_cost": [1.0, 2.0, 3.0],
            "handling_cost": [4.0, 5.0, 6.0],
            "total_cost_source": [115.0, 227.0, 339.0],
            "labor_cost_tf": [5.0, 10.0, 15.0],
            "material_cost_tf": [50.0, 100.0, 150.0],
            "markup_cost_tf": [0.5, 1.0, 1.5],
            "handling_cost_tf": [2.0, 2.5, 3.0],
            "total_cost_source_tf": [57.5, 113.5, 169.5],
            "serial_number": [["SERIAL-A1"], ["SERIAL-A2"], ["SERIAL-B1"]],
            "bma_id": [None, None, None],
            "tf": [0.5] * 3,
        }
    ).lazy()


def _run_with_part_grain_rows(compute, patch_target: str) -> pl.DataFrame:
    output = MagicMock()
    with patch(patch_target, return_value=_part_grain_rows()):
        compute._compute_func(output, MagicMock(), MagicMock())
    return output.write_table.call_args.args[0]


def test_warranty_groups_by_part_key_and_preserves_upstream_voc():
    actual = _run_with_part_grain_rows(
        warranty_compute,
        "myproject.datasets.volvo.create_warranty_table.union_ev_phev",
    ).sort("claim_pk")

    assert actual.select(
        "claim_pk", "voc_code", "voc", "labor_cost", "part_cost", "extra_cost", "total_cost", "invoice_id"
    ).to_dicts() == [
        {
            "claim_pk": "VOLVO-SYNTH-VIN-SYNTH-CLAIM-2601-SYNTH-PROJECT-PART-A",
            "voc_code": "VOCAUT001",
            "voc": "[Common] Low Voltage (Cell Deviation)",
            "labor_cost": 30.0,
            "part_cost": 300.0,
            "extra_cost": 12.0,
            "total_cost": 342.0,
            "invoice_id": "OC-SYNTH-DOCUMENT",
        },
        {
            "claim_pk": "VOLVO-SYNTH-VIN-SYNTH-CLAIM-2601-SYNTH-PROJECT-PART-B",
            "voc_code": "VOCAUT007",
            "voc": "[Common] Safety Diagnostics (Others)",
            "labor_cost": 30.0,
            "part_cost": 300.0,
            "extra_cost": 9.0,
            "total_cost": 339.0,
            "invoice_id": "OC-SYNTH-DOCUMENT",
        },
    ]


def test_warranty_serial_number_uses_bma_id_for_phev_and_serial_for_ev():
    rows = _part_grain_rows().with_columns(
        pl.Series("source", ["EV", "PHEV", "PHEV"]),
        pl.Series("bma_id", [None, "BMA-A2", None], dtype=pl.Utf8),
    )
    output = MagicMock()
    with patch(
        "myproject.datasets.volvo.create_warranty_table.union_ev_phev",
        return_value=rows,
    ):
        warranty_compute._compute_func(output, MagicMock(), MagicMock())

    actual = output.write_table.call_args.args[0]
    serials = {
        (row["claim_pk"], tuple(row["serial_number"] or []))
        for row in actual.select("claim_pk", "serial_number").to_dicts()
    }
    assert serials == {
        ("VOLVO-SYNTH-VIN-SYNTH-CLAIM-2601-SYNTH-PROJECT-PART-A", ("SERIAL-A1",)),
        ("VOLVO-SYNTH-VIN-SYNTH-CLAIM-2601-SYNTH-PROJECT-PART-A", ("BMA-A2",)),
        ("VOLVO-SYNTH-VIN-SYNTH-CLAIM-2601-SYNTH-PROJECT-PART-B", ()),
    }


def test_warranty_serial_number_dedupes_bma_id_and_keeps_serial_for_phev_620d():
    part_620d = _part_grain_rows().with_columns(
        pl.Series("source", ["PHEV", "PHEV", "PHEV"]),
        pl.Series("project", ["SYNTH-PROJECT", "SYNTH-PROJECT", "620D"]),
        pl.Series("bma_id", ["BMA-A", "BMA-A", None], dtype=pl.Utf8),
    )
    # 620D 그룹에 같은 serial 행을 하나 더 넣어 중복 제거를 검증한다.
    rows = pl.concat([part_620d, part_620d.filter(pl.col("project") == "620D")])
    output = MagicMock()
    with patch(
        "myproject.datasets.volvo.create_warranty_table.union_ev_phev",
        return_value=rows,
    ):
        warranty_compute._compute_func(output, MagicMock(), MagicMock())

    actual = output.write_table.call_args.args[0]
    serials = {
        row["claim_pk"]: row["serial_number"]
        for row in actual.select("claim_pk", "serial_number").to_dicts()
    }
    assert serials == {
        "VOLVO-SYNTH-VIN-SYNTH-CLAIM-2601-SYNTH-PROJECT-PART-A": ["BMA-A"],
        "VOLVO-SYNTH-VIN-SYNTH-CLAIM-2601-620D-PART-B": ["SERIAL-B1"],
    }


def test_part_labor_and_extra_claim_pk_match_part_grain_warranty_pk():
    expected_claim_pks = {
        "VOLVO-SYNTH-VIN-SYNTH-CLAIM-2601-SYNTH-PROJECT-PART-A",
        "VOLVO-SYNTH-VIN-SYNTH-CLAIM-2601-SYNTH-PROJECT-PART-B",
    }

    outputs = [
        _run_with_part_grain_rows(
            part_compute,
            "myproject.datasets.volvo.create_part_item_table.union_ev_phev",
        ),
        _run_with_part_grain_rows(
            labor_compute,
            "myproject.datasets.volvo.create_labor_item_table.union_ev_phev",
        ),
        _run_with_part_grain_rows(
            extra_compute,
            "myproject.datasets.volvo.create_extra_item_table.union_ev_phev",
        ),
    ]

    for output in outputs:
        assert set(output.get_column("claim_pk")) == expected_claim_pks


def test_dtc_claim_pk_and_sequence_are_partitioned_by_part_grain():
    output = MagicMock()
    with patch(
        "myproject.datasets.volvo.create_dtc_table.union_ev_phev",
        return_value=_part_grain_rows(),
    ):
        dtc_compute._compute_func(MagicMock(), MagicMock(), output)

    actual = output.write_table.call_args.args[0].collect().sort("dtc_pk")
    assert actual.select("dtc_pk", "claim_pk").to_dicts() == [
        {
            "dtc_pk": "VOLVO-SYNTH-VIN-SYNTH-CLAIM-2601-SYNTH-PROJECT-PART-A-dtc-1",
            "claim_pk": "VOLVO-SYNTH-VIN-SYNTH-CLAIM-2601-SYNTH-PROJECT-PART-A",
        },
        {
            "dtc_pk": "VOLVO-SYNTH-VIN-SYNTH-CLAIM-2601-SYNTH-PROJECT-PART-A-dtc-2",
            "claim_pk": "VOLVO-SYNTH-VIN-SYNTH-CLAIM-2601-SYNTH-PROJECT-PART-A",
        },
        {
            "dtc_pk": "VOLVO-SYNTH-VIN-SYNTH-CLAIM-2601-SYNTH-PROJECT-PART-B-dtc-1",
            "claim_pk": "VOLVO-SYNTH-VIN-SYNTH-CLAIM-2601-SYNTH-PROJECT-PART-B",
        },
    ]


def test_attachment_aggregates_every_part_claim_and_repair_event_link_per_file():
    actual = _run_with_part_grain_rows(
        attachment_compute,
        "myproject.datasets.volvo.create_attachment_table.union_ev_phev",
    ).sort("claim_attachment_pk")

    expected_linked_pks = {
        "VOLVO-SYNTH-VIN-SYNTH-CLAIM-2601-SYNTH-PROJECT-PART-A",
        "VOLVO-SYNTH-VIN-SYNTH-CLAIM-2601-SYNTH-PROJECT-PART-B",
        "VOLVO-SYNTH-VIN-2026-01-10",
    }
    assert actual.height == 2
    for row in actual.select("claim_attachment_pk", "linked_pks").to_dicts():
        assert set(row["linked_pks"]) == expected_linked_pks


def test_master_preserves_upstream_voc_code_and_voc():
    actual = _run_with_part_grain_rows(
        master_compute,
        "myproject.datasets.volvo.create_master_table.union_ev_phev",
    )

    assert actual.select("voc_code", "voc").to_dicts() == [
        {
            "voc_code": "VOCAUT001",
            "voc": "[Common] Low Voltage (Cell Deviation)",
        },
        {
            "voc_code": "VOCAUT001",
            "voc": "[Common] Low Voltage (Cell Deviation)",
        },
        {
            "voc_code": "VOCAUT007",
            "voc": "[Common] Safety Diagnostics (Others)",
        },
    ]


def _warranty_frame(claim_pk: str, *, voc_code: str | None = None) -> pl.DataFrame:
    row = {name: None for name in WarrantyClaim.SCHEMA.names()}
    row.update(
        {
            "claim_pk": claim_pk,
            "claim_id": claim_pk,
            "customer_id": "VOLVO" if voc_code else "FCA",
            "mileage_type": "kilometer",
            "voc": "[Common] Safety Diagnostics (Others)" if voc_code else None,
        }
    )
    frame = pl.DataFrame([row], schema=WarrantyClaim.SCHEMA)
    if voc_code:
        frame = frame.with_columns(pl.lit(voc_code).alias("voc_code"))
    return frame


def test_merged_warranty_preserves_volvo_voc_code_and_null_fills_other_customers():
    empty = pl.DataFrame(schema=WarrantyClaim.SCHEMA)
    frames = [empty] * 15
    frames[0] = _warranty_frame("FCA-CLAIM")
    frames[9] = _warranty_frame("VOLVO-CLAIM", voc_code="VOCAUT007")
    inputs = []
    for frame in frames:
        source = MagicMock()
        source.polars.return_value = frame
        inputs.append(source)

    output = MagicMock()
    merge_warranty_compute._compute_func(output, *inputs)
    actual = output.write_table.call_args.args[0].sort("claim_pk")

    assert actual.select("claim_pk", "voc_code").to_dicts() == [
        {"claim_pk": "FCA-CLAIM", "voc_code": None},
        {"claim_pk": "VOLVO-CLAIM", "voc_code": "VOCAUT007"},
    ]


class _EagerInput:
    def __init__(self, df: pl.DataFrame):
        self._df = df

    def polars(self):
        return self._df


def test_invoice_claim_link_passes_part_grain_claim_pk_without_rewriting():
    claim_pks = [
        "VOLVO-SYNTH-VIN-SYNTH-CLAIM-2601-SYNTH-PROJECT-PART-A",
        "VOLVO-SYNTH-VIN-SYNTH-CLAIM-2601-SYNTH-PROJECT-PART-B",
    ]
    claims = pl.DataFrame(
        {
            "invoice_id": ["OC-SYNTH-DOCUMENT"] * 2,
            "invoice_date": [date(2026, 2, 1)] * 2,
            "claim_pk": claim_pks,
            "repair_event_pk": ["VOLVO-SYNTH-VIN-2026-01-10"] * 2,
            "project": ["SYNTH-PROJECT"] * 2,
            "labor_cost_tf": [15.0, 15.0],
            "part_cost_tf": [150.0, 150.0],
            "extra_cost_tf": [6.0, 4.5],
            "total_cost_tf": [171.0, 169.5],
            "currency_code": ["USD"] * 2,
            "exchange_rate_to_usd": [1.0] * 2,
            "labor_cost_usd_tf": [15.0, 15.0],
            "part_cost_usd_tf": [150.0, 150.0],
            "extra_cost_usd_tf": [6.0, 4.5],
            "total_cost_usd_tf": [171.0, 169.5],
            "claim_category": ["General", "Specific"],
        }
    )
    pdf_invoice = pl.DataFrame(
        {
            "document_number": ["SYNTH-DOCUMENT"],
            "spec_site_join": ["27556"],
            "invoice_seg": ["SYNTH-SEGMENT"],
        }
    )
    invoice_output = MagicMock()
    claim_link_output = MagicMock()
    project_link_output = MagicMock()

    invoice_compute._compute_func(
        invoice_output,
        claim_link_output,
        project_link_output,
        _EagerInput(claims),
        _EagerInput(pdf_invoice),
    )

    actual = claim_link_output.write_table.call_args.args[0]
    assert actual.get_column("claim_pk").to_list() == claim_pks
    assert actual.get_column("invoice_pk").unique().to_list() == [
        "VOLVO-OC-SYNTH-SEGMENT-SYNTH-DOCUMENT-2026-02-01"
    ]
