"""Billing Entry 데이터셋의 스키마와 검증 계약.

`entry_type` 의미:
- Original: 최초 Invoice 금액이며 플러스 금액이어야 한다.
- Reversal: 최초 Invoice 금액을 전액 취소하며 마이너스 금액이어야 한다.
- Revised: 최초 Invoice 금액을 취소하고 수정된 금액으로 재발행하며 플러스 금액이어야 한다.
- Settlement: 최초 Invoice 금액에서 일부 금액만큼 감액하며 마이너스 금액이어야 한다.

`input_source` 의미:
- Invoice: Invoice 데이터에서 최초 청구 정보를 생성한 경우.
- Pipeline: 기존 파이프라인 식별자와의 호환성을 위한 레거시 값.
- ClaimGuard: ClaimGuard에서 직접 매뉴얼로 수정된 Invoice를 입력한 경우.

`billing_round`는 협상 과정에서 Invoice가 여러 차례 수정될 때 1, 2, 3 순서로
증가하는 수정 차수다.
"""

import polars as pl
from transforms import expectations as E
from transforms.api import Check

from myproject.schemas._checks import check_label, required_is_in


class BillingEntry:
    ENTRY_TYPES = ("Original", "Reversal", "Revised", "Settlement")
    INPUT_SOURCES = ("Invoice", "Pipeline", "ClaimGuard")
    BILLING_ROUNDS = (1, 2, 3)

    SCHEMA = pl.Schema(
        {
            "billing_pk": pl.Utf8,
            "claim_pk": pl.Utf8,
            "invoice_pk": pl.Utf8,
            "billing_round": pl.Int64,
            "entry_type": pl.Utf8,
            "input_source": pl.Utf8,
            "status": pl.Utf8,
            "created_at": pl.Datetime("us"),
            "created_by": pl.Utf8,
            "currency_code": pl.Utf8,
            "exchange_rate_to_usd": pl.Float64,
            "labor_cost": pl.Float64,
            "part_cost": pl.Float64,
            "extra_cost": pl.Float64,
            "total_cost": pl.Float64,
            "labor_cost_usd": pl.Float64,
            "part_cost_usd": pl.Float64,
            "extra_cost_usd": pl.Float64,
            "total_cost_usd": pl.Float64,
            "labor_cost_tf": pl.Float64,
            "part_cost_tf": pl.Float64,
            "extra_cost_tf": pl.Float64,
            "total_cost_tf": pl.Float64,
            "labor_cost_tf_usd": pl.Float64,
            "part_cost_tf_usd": pl.Float64,
            "extra_cost_tf_usd": pl.Float64,
            "total_cost_tf_usd": pl.Float64,
        }
    )

    PRIMARY_KEY = "billing_pk"

    (
        billing_pk,
        claim_pk,
        invoice_pk,
        billing_round,
        entry_type,
        input_source,
        status,
        created_at,
        created_by,
        currency_code,
        exchange_rate_to_usd,
        labor_cost,
        part_cost,
        extra_cost,
        total_cost,
        labor_cost_usd,
        part_cost_usd,
        extra_cost_usd,
        total_cost_usd,
        labor_cost_tf,
        part_cost_tf,
        extra_cost_tf,
        total_cost_tf,
        labor_cost_tf_usd,
        part_cost_tf_usd,
        extra_cost_tf_usd,
        total_cost_tf_usd,
    ) = SCHEMA.names()

    @classmethod
    def checks(cls, prefix: str = "") -> list[Check]:
        label = check_label(prefix)
        return [
            Check(E.primary_key(cls.PRIMARY_KEY), f"{label}Primary key", on_error="FAIL"),
            Check(E.schema().equals(cls.SCHEMA), f"{label}Schema", on_error="FAIL"),
            Check(
                E.all(
                    E.col(cls.billing_round).non_null(),
                    E.col(cls.billing_round).is_in(*cls.BILLING_ROUNDS),
                ),
                f"{label}Billing round must be 1, 2, or 3",
                on_error="FAIL",
            ),
            Check(
                required_is_in(cls.entry_type, cls.ENTRY_TYPES),
                f"{label}Entry type must be valid",
                on_error="FAIL",
            ),
            Check(
                required_is_in(cls.input_source, cls.INPUT_SOURCES),
                f"{label}Input source must be valid",
                on_error="FAIL",
            ),
        ]
