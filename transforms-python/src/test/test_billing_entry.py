from datetime import date, datetime
import importlib.util
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import polars as pl


def test_billing_entry_modules_exist():
    assert importlib.util.find_spec("myproject.schemas.billing_entry") is not None
    assert importlib.util.find_spec(
        "myproject.datasets.volvo.create_billing_entry_table"
    ) is not None
    assert importlib.util.find_spec(
        "myproject.datasets.merge.merge_billing_entry_table"
    ) is not None


def test_billing_entry_schema_defines_operational_contract():
    from myproject.schemas.billing_entry import BillingEntry

    assert BillingEntry.STATUSES == ("Confirmed", "Draft")
    assert not hasattr(BillingEntry, "INPUT_SOURCES")
    assert not hasattr(BillingEntry, "BILLING_ROUNDS")
    assert "input_source" not in BillingEntry.SCHEMA
    assert BillingEntry.SCHEMA.names()[:12] == [
        "billing_pk",
        "billing_title",
        "claim_pk",
        "claim_id",
        "vin",
        "invoice_pk",
        "invoice_id",
        "billing_round",
        "entry_type",
        "status",
        "created_at",
        "created_by",
    ]


def test_volvo_billing_checks_require_non_null_invoice_pk():
    from myproject.datasets.volvo import create_billing_entry_table as billing_module

    check_factory = getattr(billing_module, "_volvo_billing_checks", None)
    assert check_factory is not None

    invoice_checks = [
        check
        for check in check_factory()
        if check.name == "Invoice PK must be non-null"
    ]
    assert len(invoice_checks) == 1
    assert invoice_checks[0].on_error == "FAIL"


class _Input:
    def __init__(self, df: pl.DataFrame):
        self._df = df

    def polars(self, *, lazy: bool = False):
        return self._df.lazy() if lazy else self._df


def _part_grain_rows() -> pl.LazyFrame:
    return pl.DataFrame(
        {
            "vin": ["SYNTH-VIN", "SYNTH-VIN", "SYNTH-VIN"],
            "claim_number": ["CLAIM-A", "CLAIM-A", "CLAIM-B"],
            "period": ["2601", "2601", "2601"],
            "project": ["PROJECT-A", "PROJECT-A", "PROJECT-B"],
            "source": ["EV", "EV", "PHEV"],
            "part_key": ["PART-A", "PART-A", "PART-B"],
            "supplier_code": ["30676", "30676", "27556"],
            "supplier_site": ["WA", "WA", "OC"],
            "invoice_seg": ["Luqiao", "Luqiao", "SEG"],
            "document_number": ["DOC-1", "DOC-1", "OC-2601-PHEV"],
            "invoiceDate": [
                date(2026, 2, 1),
                date(2026, 2, 1),
                date(2026, 2, 20),
            ],
            "currency": ["USD", "USD", "USD"],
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
        }
    ).lazy()


def _run_billing_transform(rows: pl.LazyFrame) -> pl.DataFrame:
    from myproject.datasets.volvo.create_billing_entry_table import (
        compute as billing_compute,
    )

    output = MagicMock()
    with patch(
        "myproject.datasets.volvo.create_billing_entry_table.union_ev_phev",
        return_value=rows,
        create=True,
    ):
        billing_compute._compute_func(output, MagicMock(), MagicMock())
    return output.write_table.call_args.args[0]


def test_volvo_billing_entry_matches_claim_invoice_and_cost_contracts():
    from myproject.schemas.billing_entry import BillingEntry

    seoul = ZoneInfo("Asia/Seoul")
    started_at = datetime.now(seoul).replace(tzinfo=None)
    actual = _run_billing_transform(_part_grain_rows()).sort("claim_pk")
    finished_at = datetime.now(seoul).replace(tzinfo=None)

    assert actual.schema == BillingEntry.SCHEMA
    created_at = actual.get_column(BillingEntry.created_at)
    assert created_at.dtype == pl.Datetime("us")
    assert created_at.null_count() == 0
    assert created_at.n_unique() == 1
    assert started_at <= created_at.item(0) <= finished_at
    assert actual.select(
        "billing_pk",
        "billing_title",
        "claim_pk",
        "claim_id",
        "vin",
        "invoice_pk",
        "invoice_id",
        "billing_round",
        "entry_type",
        "status",
        "created_by",
        "currency_code",
        "exchange_rate_to_usd",
        "labor_cost",
        "part_cost",
        "extra_cost",
        "total_cost",
        "labor_cost_tf",
        "part_cost_tf",
        "extra_cost_tf",
        "total_cost_tf",
        "total_cost_tf_usd",
    ).to_dicts() == [
        {
            "billing_pk": "VOLVO-SYNTH-VIN-CLAIM-A-2601-PROJECT-A-PART-A-1",
            "billing_title": "CLAIM-A-Original",
            "claim_pk": "VOLVO-SYNTH-VIN-CLAIM-A-2601-PROJECT-A-PART-A",
            "claim_id": "CLAIM-A",
            "vin": "SYNTH-VIN",
            "invoice_pk": "VOLVO-WA-Common-DOC-1-2026-02-01",
            "invoice_id": "DOC-1",
            "billing_round": 1,
            "entry_type": "Original",
            "status": "Confirmed",
            "created_by": "Pipeline",
            "currency_code": "USD",
            "exchange_rate_to_usd": 1.0,
            "labor_cost": 30.0,
            "part_cost": 300.0,
            "extra_cost": 12.0,
            "total_cost": 342.0,
            "labor_cost_tf": 15.0,
            "part_cost_tf": 150.0,
            "extra_cost_tf": 6.0,
            "total_cost_tf": 171.0,
            "total_cost_tf_usd": 171.0,
        },
        {
            "billing_pk": "VOLVO-SYNTH-VIN-CLAIM-B-2601-PROJECT-B-PART-B-1",
            "billing_title": "CLAIM-B-Original",
            "claim_pk": "VOLVO-SYNTH-VIN-CLAIM-B-2601-PROJECT-B-PART-B",
            "claim_id": "CLAIM-B",
            "vin": "SYNTH-VIN",
            "invoice_pk": "VOLVO-OC-SEG-OC-2601-PHEV-2026-02-20",
            "invoice_id": "OC-2601-PHEV",
            "billing_round": 1,
            "entry_type": "Original",
            "status": "Confirmed",
            "created_by": "Pipeline",
            "currency_code": "USD",
            "exchange_rate_to_usd": 1.0,
            "labor_cost": 30.0,
            "part_cost": 300.0,
            "extra_cost": 9.0,
            "total_cost": 339.0,
            "labor_cost_tf": 15.0,
            "part_cost_tf": 150.0,
            "extra_cost_tf": 4.5,
            "total_cost_tf": 169.5,
            "total_cost_tf_usd": 169.5,
        },
    ]

    for base_name in ("labor", "part", "extra", "total"):
        assert actual.get_column(f"{base_name}_cost_usd").equals(
            actual.get_column(f"{base_name}_cost")
        )
        assert actual.get_column(f"{base_name}_cost_tf_usd").equals(
            actual.get_column(f"{base_name}_cost_tf")
        )


def test_billing_entry_uses_upstream_supplier_site_without_remapping():
    row = (
        _part_grain_rows()
        .filter(pl.col("claim_number") == "CLAIM-B")
        .collect()
        .with_columns(
            pl.lit("30676").alias("supplier_code"),
            pl.lit("OC").alias("supplier_site"),
            pl.lit("DOC-UPSTREAM").alias("document_number"),
            pl.lit(date(2026, 2, 20)).alias("invoiceDate"),
        )
        .lazy()
    )

    actual = _run_billing_transform(row)

    assert actual.get_column("invoice_pk").item() == (
        "VOLVO-OC-SEG-DOC-UPSTREAM-2026-02-20"
    )


def test_billing_entry_does_not_recreate_missing_upstream_invoice_id():
    row = (
        _part_grain_rows()
        .filter(pl.col("claim_number") == "CLAIM-B")
        .collect()
        .with_columns(
            pl.lit(None, dtype=pl.Utf8).alias("document_number"),
            pl.lit(None, dtype=pl.Date).alias("invoiceDate"),
        )
        .lazy()
    )

    actual = _run_billing_transform(row)

    assert actual.get_column("invoice_pk").item() is None


def test_phev_invoice_segment_uses_common_after_the_unified_invoice_cutoff():
    base = (
        _part_grain_rows()
        .filter(pl.col("source") == "PHEV")
        .collect()
    )
    pre_cutoff = base.with_columns(
        pl.lit("CLAIM-PRE").alias("claim_number"),
        pl.lit("PART-PRE").alias("part_key"),
        pl.lit("Chengdu").alias("invoice_seg"),
        pl.lit("DOC-PRE").alias("document_number"),
        pl.lit(date(2026, 5, 31)).alias("invoiceDate"),
    )
    post_cutoff = base.with_columns(
        pl.lit("CLAIM-POST").alias("claim_number"),
        pl.lit("PART-POST").alias("part_key"),
        pl.lit("Chengdu").alias("invoice_seg"),
        pl.lit("DOC-POST").alias("document_number"),
        pl.lit(date(2026, 6, 1)).alias("invoiceDate"),
    )

    actual = (
        _run_billing_transform(pl.concat([pre_cutoff, post_cutoff]).lazy())
        .select("claim_pk", "invoice_pk")
        .sort("claim_pk")
        .to_dicts()
    )

    assert actual == [
        {
            "claim_pk": "VOLVO-SYNTH-VIN-CLAIM-POST-2601-PROJECT-B-PART-POST",
            "invoice_pk": "VOLVO-OC-Common-DOC-POST-2026-06-01",
        },
        {
            "claim_pk": "VOLVO-SYNTH-VIN-CLAIM-PRE-2601-PROJECT-B-PART-PRE",
            "invoice_pk": "VOLVO-OC-Chengdu-DOC-PRE-2026-05-31",
        },
    ]


def test_volvo_billing_entry_preserves_exact_schema_for_empty_input():
    from myproject.schemas.billing_entry import BillingEntry

    actual = _run_billing_transform(_part_grain_rows().head(0))

    assert actual.height == 0
    assert actual.schema == BillingEntry.SCHEMA


def test_merge_billing_entry_preserves_schema_and_sanitizes_nan():
    from myproject.datasets.merge.merge_billing_entry_table import (
        compute as merge_compute,
    )
    from myproject.schemas.billing_entry import BillingEntry

    source = pl.DataFrame(
        {
            name: [
                1
                if dtype == pl.Int64
                else "SYNTH"
                if dtype == pl.Utf8
                else datetime(2026, 1, 1)
                if isinstance(dtype, pl.Datetime)
                else float("nan")
            ]
            for name, dtype in BillingEntry.SCHEMA.items()
        },
        schema=BillingEntry.SCHEMA,
    )
    output = MagicMock()

    merge_compute._compute_func(output, _Input(source))
    actual = output.write_table.call_args.args[0]

    assert actual.schema == BillingEntry.SCHEMA
    assert actual.get_column("labor_cost").item() is None
