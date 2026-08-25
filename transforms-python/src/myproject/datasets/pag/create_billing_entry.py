"""PAG Billing Entry — Common Table의 claim 단위 청구 금액을 Billing Entry로 만든다.

입력인 `[Common] Concat Analysed & Nonrequested`는 이미 claim grain
(vin + claimNo + debit_note_number)이므로 별도 집계 없이 1:1로 변환한다.
Warranty Claim(create_warranty_table)과 같은 grain이라 claim_pk가 그대로 맞는다.

최초 Invoice 입력이므로 `billing_round = 1`, `entry_type = "Original"`,
`created_by = "Pipeline"`을 기록하고 `created_at`은 KST 현재 시각으로 생성한다.
감액·취소는 상태 전이가 아니라 Reversal/Settlement 엔트리 추가로 표현한다.

금액은 자사 분담 금액인 `total_cost_tf`(= Common Table의 `total_sum`)와 그 USD
환산액 `total_cost_tf_usd`(= `total_sum_usd`)만 남긴다. 비용 세부 항목은 Billing
Entry 객체 타입에 노출되지 않으므로 PAG Warranty Claim에서 조회한다.

invoice_pk는 PAG Invoice(create_invoice_table)와 반드시 같아야 하므로 동일하게
`pag_invoice_pk_expr()`를 사용한다. Warranty Claim과 마찬가지로
invoice_id = transaction_number, invoice_date = service_date이며, 둘 중 하나라도
없으면 Invoice 자체가 만들어지지 않으므로(= 아직 청구되지 않은 claim) 해당 행은
Billing Entry에서 제외한다. BillingEntry 계약이 invoice_pk non-null을 요구한다.

모든 PK는 _pk 모듈의 공통 헬퍼로 생성한다.
"""

from datetime import datetime
from zoneinfo import ZoneInfo

import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ...schemas.billing_entry import BillingEntry
from ..shared import sanitize_nan
from ._pk import pag_claim_pk_expr, pag_invoice_pk_expr

# Common Table의 청구 관련 컬럼 → Invoice PK 규칙이 기대하는 이름
INVOICE_ID_SOURCE = "transaction_number"
INVOICE_DATE_SOURCE = "service_date"

BILLING_ROUND = 1
ENTRY_TYPE = "Original"


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.91d2cf16-b7b9-4829-8d7f-a4bef7a87b8a",
        checks=BillingEntry.checks(),
    ),
    common=Input("ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357"),
)
def compute(
    output_dataset: LightweightOutput,
    common: LightweightInput,
) -> None:
    billing_round = pl.lit(BILLING_ROUND, dtype=pl.Int64)
    created_at = datetime.now(ZoneInfo("Asia/Seoul")).replace(tzinfo=None)

    invoiced = (
        common.polars()
        .rename(
            {
                INVOICE_ID_SOURCE: "invoice_id",
                INVOICE_DATE_SOURCE: "invoice_date",
            }
        )
        .filter(
            pl.col("invoice_id").is_not_null() & pl.col("invoice_date").is_not_null()
        )
    )

    result = (
        invoiced.select(
            pl.concat_str(
                [pag_claim_pk_expr(), billing_round.cast(pl.Utf8)],
                separator="-",
            ).alias(BillingEntry.billing_pk),
            pl.concat_str(
                [pl.col("claimNo"), pl.lit(ENTRY_TYPE)],
                separator="-",
            ).alias(BillingEntry.billing_title),
            pag_claim_pk_expr().alias(BillingEntry.claim_pk),
            pl.col("claimNo").alias(BillingEntry.claim_id),
            pl.col("vin").alias(BillingEntry.vin),
            pag_invoice_pk_expr().alias(BillingEntry.invoice_pk),
            pl.col("invoice_id").alias(BillingEntry.invoice_id),
            billing_round.alias(BillingEntry.billing_round),
            pl.lit(ENTRY_TYPE).alias(BillingEntry.entry_type),
            pl.lit(created_at, dtype=pl.Datetime("us")).alias(BillingEntry.created_at),
            pl.lit("Pipeline").alias(BillingEntry.created_by),
            pl.col("currency").alias(BillingEntry.currency_code),
            pl.col("exchange_rate_to_usd").alias(BillingEntry.exchange_rate_to_usd),
            pl.col("total_sum").alias(BillingEntry.total_cost_tf),
            pl.col("total_sum_usd").alias(BillingEntry.total_cost_tf_usd),
        )
        .with_columns(pl.col("^.*cost.*$").round(2))
        .select(BillingEntry.SCHEMA.names())
        .cast(BillingEntry.SCHEMA)
        .sort(BillingEntry.billing_pk)
    )

    output_dataset.write_table(sanitize_nan(result))
