"""Billing Entry 데이터셋의 스키마와 검증 계약.

`entry_type` 의미:
- Original: 최초 Invoice 금액이며 플러스 금액이어야 한다.
- Reversal: 최초 Invoice 금액을 전액 취소하며 마이너스 금액이어야 한다.
- Revised: 최초 Invoice 금액을 취소하고 수정된 금액으로 재발행하며 플러스 금액이어야 한다.
- Settlement: 최초 Invoice 금액에서 일부 금액만큼 감액하며 마이너스 금액이어야 한다.

`status` 의미:
- Draft: 파이프라인을 통해 Original이 생성된 상태, 또는 ClaimGuard에서 Draft
  Save된 데이터. 아직 정산이 확정되지 않았다.
- Confirmed: ClaimGuard에서 Confirm Billing Entries를 실행했거나, 파이프라인을
  통해 Final Invoice가 확정된 상태.

`created_by` 의미:
- Pipeline: 파이프라인에서 생성된 데이터.
- user_id: ClaimGuard에서 Settlement Confirm을 누른 사용자의 ID.

`billing_round`는 0보다 큰 정수이며 협상 과정의 수정 차수를 나타낸다.
"""

import polars as pl
from transforms import expectations as E
from transforms.api import Check

from myproject.schemas._checks import check_label, required_is_in


class BillingEntry:
    ENTRY_TYPES = ("Original", "Reversal", "Revised", "Settlement")
    CONFIRMED = "Confirmed"
    DRAFT = "Draft"
    STATUSES = (CONFIRMED, DRAFT)

    SCHEMA = pl.Schema(
        {
            "billing_pk": pl.Utf8,
            "billing_title": pl.Utf8,
            "claim_pk": pl.Utf8,
            "claim_id": pl.Utf8,
            "vin": pl.Utf8,
            "invoice_pk": pl.Utf8,
            "invoice_id": pl.Utf8,
            "billing_round": pl.Int64,
            "entry_type": pl.Utf8,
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
        billing_title,
        claim_pk,
        claim_id,
        vin,
        invoice_pk,
        invoice_id,
        billing_round,
        entry_type,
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
                    E.col(cls.billing_round).gte(1),
                ),
                f"{label}Billing round must be greater than 0",
                on_error="FAIL",
            ),
            Check(
                required_is_in(cls.entry_type, cls.ENTRY_TYPES),
                f"{label}Entry type must be valid",
                on_error="FAIL",
            ),
            Check(
                required_is_in(cls.status, cls.STATUSES),
                f"{label}Status must be valid",
                on_error="FAIL",
            ),
            Check(
                E.col(cls.billing_title).non_null(),
                f"{label}Billing title not null",
                on_error="FAIL",
            ),
            Check(
                E.col(cls.claim_id).non_null(),
                f"{label}Claim ID not null",
                on_error="FAIL",
            ),
            Check(E.col(cls.vin).non_null(), f"{label}VIN not null", on_error="FAIL"),
            Check(
                E.col(cls.invoice_pk).non_null(),
                f"{label}Invoice PK not null",
                on_error="FAIL",
            ),
            Check(
                E.col(cls.created_at).non_null(),
                f"{label}Created at not null",
                on_error="FAIL",
            ),
            Check(
                E.col(cls.created_by).non_null(),
                f"{label}Created by not null",
                on_error="FAIL",
            ),
        ]
