"""Volvo Billing Entry — EV/PHEV 통합 청구 데이터를 part-grain으로 집계한다.

최초 Invoice 입력이므로 `billing_round = 1`, `entry_type = "Original"`,
`created_by = "Pipeline"`을 기록하고 `created_at`은 KST 현재 시각으로 생성한다.
Draft/Confirmed 상태 개념은 제거되었으므로 생성 즉시 유효한 청구 내역으로
취급하며, 감액은 상태 전이가 아니라 Reversal/Settlement 엔트리 추가로 표현한다.
`claim_id`, `vin`, `invoice_id`와 사용자용 title을 함께 기록한다.

금액은 자사 분담 금액인 `total_cost_tf`와 그 USD 환산액만 남긴다. 비용 세부
항목(labor/part/extra, TF 이전 금액)은 Billing Entry 객체 타입에 노출되지 않아
데이터셋에서도 제외하며, 비용 구성은 Volvo Warranty Claim에서 조회한다. TF
계산 자체는 Volvo Warranty Claim 계약과 동일하다.

모든 PK는 _pk 모듈의 공통 헬퍼로 생성한다. 특히 invoice_pk는 Volvo Invoice와
반드시 같아야 하므로 create_invoice_table과 동일하게 PDF Invoice를 join한 뒤
volvo_invoice_pk_expr()를 사용한다.
"""

from datetime import datetime
from zoneinfo import ZoneInfo

import polars as pl
from transforms import expectations as E
from transforms.api import Check, Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.billing_entry import BillingEntry
from ..shared import sanitize_nan
from ._pk import (
    join_volvo_pdf_invoice,
    volvo_billing_pk_expr,
    volvo_claim_pk_expr,
    volvo_invoice_id_expr,
    volvo_invoice_pk_expr,
    volvo_pdf_invoice_lookup,
)
from ._union_ev_phev import union_ev_phev


def _volvo_billing_checks() -> list[Check]:
    """공통 Billing Entry 계약에 Volvo invoice PK 필수 조건을 추가한다."""
    return BillingEntry.checks() + [
        Check(
            E.col(BillingEntry.invoice_pk).non_null(),
            "Invoice PK must be non-null",
            on_error="FAIL",
        )
    ]


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.6fbc7efe-09c6-4246-bbda-c88bfbb43918",
        checks=_volvo_billing_checks(),
    ),
    volvo_ev=Input("ri.foundry.main.dataset.d5b4aeb3-95c5-4e28-aa56-8e7e6aeb0c3e"),
    volvo_phev=Input("ri.foundry.main.dataset.2bd7cda5-ffc1-4e4e-8bf4-e7ea5e77a4cf"),
    pdf_invoice=Input("ri.foundry.main.dataset.9d411212-88b1-44fe-bfef-6ac8947eb557"),
)
def compute(
    output_dataset: LightweightOutput,
    volvo_ev: LightweightInput,
    volvo_phev: LightweightInput,
    pdf_invoice: LightweightInput,
) -> None:
    exchange_rate = pl.lit(1.0, dtype=pl.Float64)
    billing_round = pl.lit(1, dtype=pl.Int64)
    created_at = datetime.now(ZoneInfo("Asia/Seoul")).replace(tzinfo=None)

    aggregated = (
        union_ev_phev(volvo_ev, volvo_phev)
        .group_by("vin", "claim_number", "period", "project", "source", "part_key")
        .agg(
            pl.first("supplier_site"),
            pl.first("invoice_seg"),
            pl.first("document_number"),
            pl.first("invoiceDate"),
            pl.first("currency"),
            # Billing Entry는 자사 분담 금액만 보관하므로 비용 세부 항목은
            # 집계하지 않는다. 비용 구성은 Warranty Claim 계층에서 조회한다.
            pl.col("total_cost_source_tf").sum().alias("total_cost_tf"),
        )
        .with_columns(
            volvo_claim_pk_expr().alias(BillingEntry.claim_pk),
            volvo_invoice_id_expr().alias("invoice_id"),
        )
    )

    # invoice_pk는 Volvo Invoice와 반드시 동일해야 하므로, document_number가
    # PDF Invoice에 실제로 존재하는지로 분기한다. document_number는 미매칭
    # 건에도 대체 ID가 채워져 있어 non-null 여부로는 판단할 수 없다.
    with_invoice_pk = join_volvo_pdf_invoice(
        aggregated,
        volvo_pdf_invoice_lookup(pdf_invoice),
        document_number_col="document_number",
    ).with_columns(
        volvo_invoice_pk_expr(
            document_number_col="document_number",
            invoice_date_col="invoiceDate",
        ).alias(BillingEntry.invoice_pk)
    )

    result = (
        with_invoice_pk
        .select(
            volvo_billing_pk_expr(
                billing_round, claim_pk_col=BillingEntry.claim_pk
            ).alias(BillingEntry.billing_pk),
            pl.concat_str(
                [pl.col("claim_number"), pl.lit("Original")],
                separator="-",
            ).alias(BillingEntry.billing_title),
            pl.col(BillingEntry.claim_pk),
            pl.col("claim_number").alias(BillingEntry.claim_id),
            pl.col("vin").alias(BillingEntry.vin),
            pl.col(BillingEntry.invoice_pk),
            pl.col("invoice_id").alias(BillingEntry.invoice_id),
            billing_round.alias(BillingEntry.billing_round),
            pl.lit("Original").alias(BillingEntry.entry_type),
            pl.lit(created_at, dtype=pl.Datetime("us")).alias(
                BillingEntry.created_at
            ),
            pl.lit("Pipeline").alias(BillingEntry.created_by),
            pl.col("currency").alias(BillingEntry.currency_code),
            exchange_rate.alias(BillingEntry.exchange_rate_to_usd),
            pl.col("total_cost_tf").alias(BillingEntry.total_cost_tf),
            (pl.col("total_cost_tf") * exchange_rate).alias(
                BillingEntry.total_cost_tf_usd
            ),
        )
        .with_columns(pl.col("^.*cost.*$").round(2))
        .collect()
        .select(BillingEntry.SCHEMA.names())
        .cast(BillingEntry.SCHEMA)
    )

    output_dataset.write_table(sanitize_nan(result))
