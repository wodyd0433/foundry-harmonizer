"""Billing Entry 데이터셋의 스키마와 검증 계약.

데이터셋 컬럼은 Billing Entry 객체 타입에 매핑된 속성과 1:1로 일치한다. 객체
타입의 속성 17개 중 edit-only인 `validation_rule_pk`(파이프라인이 값을 만들지
않고 Action 편집으로만 채운다)와 제거 예정인 `status`를 제외한 15개가 여기의
스키마다. 객체 타입에 노출되지 않는 컬럼을 데이터셋에만 남겨 두면 어느 쪽이
정답인지 알 수 없어지므로 그런 컬럼은 두지 않는다.

그래서 비용 세부 항목(labor/part/extra 구분, TF 적용 이전 금액, USD 환산 금액)은
싣지 않는다. Billing Entry는 "청구·조정 금액이 얼마인가"만 다루고 자사 분담
금액인 `total_cost_tf`와 그 USD 환산액 `total_cost_tf_usd`만 보관한다. 비용
구성은 Warranty Claim 계층에서 조회한다.

`entry_type` 의미:
- Original: 최초 Invoice 금액이며 플러스 금액이어야 한다.
- Reversal: 최초 Invoice 금액을 전액 취소하며 마이너스 금액이어야 한다.
- Revised: 최초 Invoice 금액을 취소하고 수정된 금액으로 재발행하며 플러스 금액이어야 한다.
- Settlement: 최초 Invoice 금액에서 일부 금액만큼 감액하며 마이너스 금액이어야 한다.

Draft/Confirmed 상태 개념은 제거되었다. 생성된 Billing Entry는 모두 유효한
청구·조정 내역으로 간주하며, 취소는 상태 전이가 아니라 Reversal 또는 Settlement
엔트리를 추가하거나 해당 엔트리를 삭제하는 방식으로 표현한다. 따라서 Settlement
집계도 상태와 무관하게 active Billing Entry 전량을 합산한다.

`created_by` 의미:
- Pipeline: 파이프라인에서 생성된 데이터.
- user_id: ClaimGuard에서 Billing Entry를 생성한 사용자의 ID.

`billing_round`는 0보다 큰 정수이며 협상 과정의 수정 차수를 나타낸다.
"""

import polars as pl
from transforms import expectations as E
from transforms.api import Check

from myproject.schemas._checks import check_label, required_is_in


class BillingEntry:
    ENTRY_TYPES = ("Original", "Reversal", "Revised", "Settlement")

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
            "created_at": pl.Datetime("us"),
            "created_by": pl.Utf8,
            "currency_code": pl.Utf8,
            "exchange_rate_to_usd": pl.Float64,
            "total_cost_tf": pl.Float64,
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
        created_at,
        created_by,
        currency_code,
        exchange_rate_to_usd,
        total_cost_tf,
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
