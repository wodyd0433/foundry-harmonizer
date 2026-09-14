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
        "myproject.datasets.pag.create_billing_entry"
    ) is not None
    assert importlib.util.find_spec(
        "myproject.datasets.merge.merge_billing_entry_table"
    ) is not None


def test_billing_entry_schema_defines_operational_contract():
    from myproject.schemas.billing_entry import BillingEntry

    assert not hasattr(BillingEntry, "STATUSES")
    assert not hasattr(BillingEntry, "CONFIRMED")
    assert not hasattr(BillingEntry, "DRAFT")
    assert not hasattr(BillingEntry, "INPUT_SOURCES")
    assert not hasattr(BillingEntry, "BILLING_ROUNDS")
    assert "input_source" not in BillingEntry.SCHEMA
    assert "status" not in BillingEntry.SCHEMA
    # 데이터셋 컬럼은 객체 타입에 매핑된 속성과 정확히 일치해야 한다.
    # 객체 타입 속성 17개 - edit-only(validation_rule_pk) - status = 15개.
    assert BillingEntry.SCHEMA.names() == [
        "billing_pk",
        "billing_title",
        "claim_pk",
        "claim_id",
        "vin",
        "invoice_pk",
        "invoice_id",
        "billing_round",
        "entry_type",
        "created_at",
        "created_by",
        "currency_code",
        "exchange_rate_to_usd",
        "total_cost_tf",
        "total_cost_tf_usd",
    ]
    # 비용 세부 항목은 객체 타입에 없으므로 데이터셋에도 두지 않는다.
    for base_name in ("labor", "part", "extra", "total"):
        for suffix in ("", "_usd", "_tf", "_tf_usd"):
            column = f"{base_name}_cost{suffix}"
            if column == "total_cost_tf" or column == "total_cost_tf_usd":
                continue
            assert column not in BillingEntry.SCHEMA
            assert not hasattr(BillingEntry, column)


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


def _pdf_invoice_rows() -> pl.DataFrame:
    """DOC-1만 실제 PDF Invoice로 존재한다. OC-2601-PHEV는 대체 ID다."""
    return pl.DataFrame(
        {
            "document_number": ["DOC-1"],
            "spec_site_join": ["30676"],
            "invoice_seg": ["Common"],
        }
    )


def _run_billing_transform(
    rows: pl.LazyFrame,
    pdf_invoice: pl.DataFrame | None = None,
) -> pl.DataFrame:
    from myproject.datasets.volvo.create_billing_entry_table import (
        compute as billing_compute,
    )

    output = MagicMock()
    pdf = _Input(_pdf_invoice_rows() if pdf_invoice is None else pdf_invoice)
    with patch(
        "myproject.datasets.volvo.create_billing_entry_table.union_ev_phev",
        return_value=rows,
        create=True,
    ):
        billing_compute._compute_func(output, MagicMock(), MagicMock(), pdf)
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
        "created_by",
        "currency_code",
        "exchange_rate_to_usd",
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
            "created_by": "Pipeline",
            "currency_code": "USD",
            "exchange_rate_to_usd": 1.0,
            "total_cost_tf": 171.0,
            "total_cost_tf_usd": 171.0,
        },
        {
            "billing_pk": "VOLVO-SYNTH-VIN-CLAIM-B-2601-PROJECT-B-PART-B-1",
            "billing_title": "CLAIM-B-Original",
            "claim_pk": "VOLVO-SYNTH-VIN-CLAIM-B-2601-PROJECT-B-PART-B",
            "claim_id": "CLAIM-B",
            "vin": "SYNTH-VIN",
            # PDF Invoice에 없는 대체 ID이므로 fallback 형식이다.
            "invoice_pk": "VOLVO-OC-2601-PHEV",
            "invoice_id": "OC-2601-PHEV",
            "billing_round": 1,
            "entry_type": "Original",
            "created_by": "Pipeline",
            "currency_code": "USD",
            "exchange_rate_to_usd": 1.0,
            "total_cost_tf": 169.5,
            "total_cost_tf_usd": 169.5,
        },
    ]

    # 환율이 1.0이므로 USD 환산액은 원금액과 같아야 한다.
    assert actual.get_column("total_cost_tf_usd").equals(
        actual.get_column("total_cost_tf")
    )


def test_billing_entry_invoice_pk_uses_pdf_site_and_segment():
    """site와 segment는 upstream 컬럼이 아니라 PDF Invoice에서 가져와야 한다.

    그래야 Volvo Invoice가 만드는 invoice_pk와 정의상 같아진다.
    """
    row = (
        _part_grain_rows()
        .filter(pl.col("claim_number") == "CLAIM-B")
        .collect()
        .with_columns(
            # upstream 값은 일부러 PDF와 다르게 둔다.
            pl.lit("WA").alias("supplier_site"),
            pl.lit("UPSTREAM-SEG").alias("invoice_seg"),
            pl.lit("DOC-UPSTREAM").alias("document_number"),
            pl.lit(date(2026, 2, 20)).alias("invoiceDate"),
        )
        .lazy()
    )
    pdf = pl.DataFrame(
        {
            "document_number": ["DOC-UPSTREAM"],
            "spec_site_join": ["27556"],
            "invoice_seg": ["Chengdu"],
        }
    )

    actual = _run_billing_transform(row, pdf)

    assert actual.get_column("invoice_pk").item() == (
        "VOLVO-OC-Chengdu-DOC-UPSTREAM-2026-02-20"
    )


def test_billing_entry_falls_back_when_document_number_is_not_a_pdf_invoice():
    """대체 ID는 non-null이어도 PDF에 없으므로 fallback 형식이어야 한다."""
    row = (
        _part_grain_rows()
        .filter(pl.col("claim_number") == "CLAIM-B")
        .collect()
        .with_columns(pl.lit("WA-2605-PHEV").alias("document_number"))
        .lazy()
    )
    pdf = pl.DataFrame(
        {
            "document_number": ["DOC-OTHER"],
            "spec_site_join": ["30676"],
            "invoice_seg": ["Common"],
        }
    )

    actual = _run_billing_transform(row, pdf)

    assert actual.get_column("invoice_pk").item() == "VOLVO-WA-2605-PHEV"


def test_billing_entry_invoice_pk_matches_volvo_invoice_pk():
    """같은 입력에 대해 Billing Entry와 Invoice의 invoice_pk가 같아야 한다."""
    from myproject.datasets.volvo.create_invoice_table import (
        compute as invoice_compute,
    )

    pdf = _pdf_invoice_rows()
    billing = _run_billing_transform(_part_grain_rows(), pdf)

    claims = pl.DataFrame(
        {
            "invoice_id": ["DOC-1", "OC-2601-PHEV"],
            "invoice_date": [date(2026, 2, 1), date(2026, 2, 20)],
            "claim_pk": ["VOLVO-CLAIM-A", "VOLVO-CLAIM-B"],
            "repair_event_pk": ["VOLVO-EVENT-A", "VOLVO-EVENT-B"],
            "project": ["PROJECT-A", "PROJECT-B"],
            "labor_cost_tf": [15.0, 15.0],
            "part_cost_tf": [150.0, 150.0],
            "extra_cost_tf": [6.0, 4.5],
            "total_cost_tf": [171.0, 169.5],
            "currency_code": ["USD", "USD"],
            "exchange_rate_to_usd": [1.0, 1.0],
            "labor_cost_usd_tf": [15.0, 15.0],
            "part_cost_usd_tf": [150.0, 150.0],
            "extra_cost_usd_tf": [6.0, 4.5],
            "total_cost_usd_tf": [171.0, 169.5],
            "claim_category": ["General", "Specific"],
        }
    )
    invoice_output = MagicMock()
    invoice_compute._compute_func(
        invoice_output, MagicMock(), MagicMock(), _Input(claims), _Input(pdf)
    )
    invoice_pks = set(
        invoice_output.write_table.call_args.args[0].get_column("invoice_pk")
    )

    assert invoice_pks == {
        "VOLVO-WA-Common-DOC-1-2026-02-01",
        "VOLVO-OC-2601-PHEV",
    }
    assert set(billing.get_column("invoice_pk")) == invoice_pks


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


def test_invoice_segment_comes_from_pdf_not_from_a_date_cutoff():
    """segment는 날짜 규칙이 아니라 PDF Invoice의 invoice_seg를 그대로 따른다."""
    base = _part_grain_rows().filter(pl.col("source") == "PHEV").collect()
    chengdu = base.with_columns(
        pl.lit("CLAIM-CHENGDU").alias("claim_number"),
        pl.lit("PART-CHENGDU").alias("part_key"),
        pl.lit("UPSTREAM-SEG").alias("invoice_seg"),
        pl.lit("DOC-CHENGDU").alias("document_number"),
        pl.lit(date(2026, 5, 31)).alias("invoiceDate"),
    )
    common = base.with_columns(
        pl.lit("CLAIM-COMMON").alias("claim_number"),
        pl.lit("PART-COMMON").alias("part_key"),
        pl.lit("UPSTREAM-SEG").alias("invoice_seg"),
        pl.lit("DOC-COMMON").alias("document_number"),
        pl.lit(date(2026, 6, 1)).alias("invoiceDate"),
    )
    pdf = pl.DataFrame(
        {
            "document_number": ["DOC-CHENGDU", "DOC-COMMON"],
            "spec_site_join": ["27556", "27556"],
            "invoice_seg": ["Chengdu", "Common"],
        }
    )

    actual = (
        _run_billing_transform(pl.concat([chengdu, common]).lazy(), pdf)
        .select("claim_pk", "invoice_pk")
        .sort("claim_pk")
        .to_dicts()
    )

    assert actual == [
        {
            "claim_pk": "VOLVO-SYNTH-VIN-CLAIM-CHENGDU-2601-PROJECT-B-PART-CHENGDU",
            "invoice_pk": "VOLVO-OC-Chengdu-DOC-CHENGDU-2026-05-31",
        },
        {
            "claim_pk": "VOLVO-SYNTH-VIN-CLAIM-COMMON-2601-PROJECT-B-PART-COMMON",
            "invoice_pk": "VOLVO-OC-Common-DOC-COMMON-2026-06-01",
        },
    ]


def test_volvo_billing_entry_preserves_exact_schema_for_empty_input():
    from myproject.schemas.billing_entry import BillingEntry

    actual = _run_billing_transform(_part_grain_rows().head(0))

    assert actual.height == 0
    assert actual.schema == BillingEntry.SCHEMA


def _synthetic_billing_row(prefix: str) -> pl.DataFrame:
    from myproject.schemas.billing_entry import BillingEntry

    return pl.DataFrame(
        {
            name: [
                1
                if dtype == pl.Int64
                else f"{prefix}-SYNTH"
                if dtype == pl.Utf8
                else datetime(2026, 1, 1)
                if isinstance(dtype, pl.Datetime)
                else float("nan")
            ]
            for name, dtype in BillingEntry.SCHEMA.items()
        },
        schema=BillingEntry.SCHEMA,
    )


def test_merge_billing_entry_preserves_schema_and_sanitizes_nan():
    from myproject.datasets.merge.merge_billing_entry_table import (
        compute as merge_compute,
    )
    from myproject.schemas.billing_entry import BillingEntry

    output = MagicMock()

    merge_compute._compute_func(
        output,
        _Input(_synthetic_billing_row("VOLVO")),
        _Input(_synthetic_billing_row("PAG")),
        _Input(_synthetic_billing_row("RSA")),
    )
    actual = output.write_table.call_args.args[0]

    assert actual.schema == BillingEntry.SCHEMA
    assert actual.get_column("total_cost_tf").to_list() == [None, None, None]


def test_merge_billing_entry_keeps_every_customer_input():
    """고객 데이터셋이 하나라도 누락되면 Ontology에서 조용히 사라진다."""
    from myproject.datasets.merge.merge_billing_entry_table import (
        compute as merge_compute,
    )

    output = MagicMock()

    merge_compute._compute_func(
        output,
        _Input(_synthetic_billing_row("VOLVO")),
        _Input(_synthetic_billing_row("PAG")),
        _Input(_synthetic_billing_row("RSA")),
    )
    actual = output.write_table.call_args.args[0]

    assert actual.height == 3
    assert actual.get_column("billing_pk").to_list() == [
        "VOLVO-SYNTH",
        "PAG-SYNTH",
        "RSA-SYNTH",
    ]
