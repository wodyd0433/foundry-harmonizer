"""PAG Billing Entry 계약 테스트.

Billing Entry는 Warranty Claim / Invoice와 PK로 이어져야만 Ontology에서 쓸모가
있다. 그래서 여기서는 (1) claim_pk가 PAG Warranty Claim 규칙과 같은지,
(2) invoice_pk가 PAG Invoice 규칙과 같은지, (3) 아직 청구되지 않은 claim이
제외되는지를 고정한다.
"""

from datetime import date, datetime
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import polars as pl


class _Input:
    def __init__(self, df: pl.DataFrame):
        self._df = df

    def polars(self, *, lazy: bool = False):
        return self._df.lazy() if lazy else self._df


def _common_rows() -> pl.DataFrame:
    """Common Table(claim grain)의 최소 컬럼 집합.

    - CLAIM-A: 정상 청구 건.
    - CLAIM-B: transaction_number 없음(= 아직 Invoice 미발행).
    - CLAIM-C: service_date 없음(= Invoice PK를 만들 수 없음).
    """
    return pl.DataFrame(
        {
            "vin": ["WP0SYNTHVIN000001", "WP0SYNTHVIN000002", "WP0SYNTHVIN000003"],
            "claimNo": ["CLAIM-A", "CLAIM-B", "CLAIM-C"],
            "debit_note_number": ["9600000001", "9600000002", "9600000003"],
            "transaction_number": ["1608429407", None, "1608429409"],
            "service_date": [date(2026, 2, 1), None, None],
            "project": ["12V", "12V", "J1"],
            "currency": ["KRW", "KRW", "KRW"],
            "exchange_rate_to_usd": [0.0007, 0.0007, 0.0007],
            "total_sum": [215307.844, 1000.0, 2000.0],
            "total_sum_usd": [157.0245, 0.7, 1.4],
        }
    )


def _run(rows: pl.DataFrame) -> pl.DataFrame:
    from myproject.datasets.pag.create_billing_entry import compute

    output = MagicMock()
    compute._compute_func(output, _Input(rows))
    return output.write_table.call_args.args[0]


def test_pag_billing_entry_maps_common_table_to_the_billing_contract():
    from myproject.schemas.billing_entry import BillingEntry

    seoul = ZoneInfo("Asia/Seoul")
    started_at = datetime.now(seoul).replace(tzinfo=None)
    actual = _run(_common_rows())
    finished_at = datetime.now(seoul).replace(tzinfo=None)

    assert actual.schema == BillingEntry.SCHEMA

    created_at = actual.get_column(BillingEntry.created_at)
    assert created_at.null_count() == 0
    assert started_at <= created_at.item(0) <= finished_at

    assert actual.drop(BillingEntry.created_at).to_dicts() == [
        {
            "billing_pk": "PAG-WP0SYNTHVIN000001-CLAIM-A-9600000001-1",
            "billing_title": "CLAIM-A-Original",
            "claim_pk": "PAG-WP0SYNTHVIN000001-CLAIM-A-9600000001",
            "claim_id": "CLAIM-A",
            "vin": "WP0SYNTHVIN000001",
            # project는 invoice_pk에서 제외된다.
            "invoice_pk": "PAG-1608429407-2026-02-01",
            "invoice_id": "1608429407",
            "billing_round": 1,
            "entry_type": "Original",
            "created_by": "Pipeline",
            "currency_code": "KRW",
            "exchange_rate_to_usd": 0.0007,
            "total_cost_tf": 215307.84,
            "total_cost_tf_usd": 157.02,
        }
    ]


def test_pag_billing_entry_excludes_claims_without_an_invoice():
    """invoice_pk를 만들 수 없는 claim은 Billing Entry가 되지 않는다.

    BillingEntry 계약이 invoice_pk non-null을 FAIL로 요구하므로, 남겨 두면
    빌드 전체가 실패한다.
    """
    actual = _run(_common_rows())

    assert actual.get_column("claim_id").to_list() == ["CLAIM-A"]
    assert actual.get_column("invoice_pk").null_count() == 0


def test_pag_billing_entry_pks_match_warranty_claim_and_invoice_rules():
    """PK 문자열을 직접 조립하지 않고 _pk 모듈 규칙과 같은 값을 내야 한다."""
    from myproject.datasets.pag._pk import pag_claim_pk_expr, pag_invoice_pk_expr

    rows = _common_rows().filter(pl.col("claimNo") == "CLAIM-A")
    expected = rows.rename(
        {"transaction_number": "invoice_id", "service_date": "invoice_date"}
    ).select(
        pag_claim_pk_expr().alias("claim_pk"),
        pag_invoice_pk_expr().alias("invoice_pk"),
    )

    actual = _run(rows)

    assert actual.get_column("claim_pk").item() == expected.get_column("claim_pk").item()
    assert (
        actual.get_column("invoice_pk").item()
        == expected.get_column("invoice_pk").item()
    )


def test_pag_billing_entry_preserves_exact_schema_for_empty_input():
    from myproject.schemas.billing_entry import BillingEntry

    actual = _run(_common_rows().head(0))

    assert actual.height == 0
    assert actual.schema == BillingEntry.SCHEMA
