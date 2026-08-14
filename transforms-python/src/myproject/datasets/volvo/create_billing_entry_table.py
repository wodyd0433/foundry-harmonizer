"""Volvo Billing Entry — EV/PHEV 통합 청구 데이터를 part-grain으로 집계한다.

최초 Invoice 입력이므로 `billing_round = 1`, `entry_type = "Original"`,
`status = "Draft"`, `created_by = "Pipeline"`을 기록하고 `created_at`은
KST 현재 시각으로 생성한다. 파이프라인이 만든 Original은 아직 정산이 확정되지
않은 상태이므로 Draft로 두고, ClaimGuard에서 Confirm Billing Entries를 실행할
때 Confirmed로 전이된다. `claim_id`, `vin`, `invoice_id`와 사용자용 title을
함께 기록한다. 비용과 TF 계산은 Volvo Warranty Claim 계약과 동일하며,
invoice PK도 Volvo Invoice 계약과 동일하게 생성한다.
"""

from datetime import datetime
from zoneinfo import ZoneInfo

import polars as pl
from transforms import expectations as E
from transforms.api import Check, Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.billing_entry import BillingEntry
from ...schemas.customer import Customer
from ..shared import sanitize_nan
from ._claim_contract import volvo_claim_pk_expr
from ._invoice_id import volvo_invoice_id_expr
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
)
def compute(
    output_dataset: LightweightOutput,
    volvo_ev: LightweightInput,
    volvo_phev: LightweightInput,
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
            pl.col("labor_cost").sum(),
            pl.col("material_cost").sum().alias("part_cost"),
            (
                pl.col("markup_cost").fill_null(0.0)
                + pl.col("handling_cost").fill_null(0.0)
            )
            .sum()
            .alias("extra_cost"),
            pl.col("total_cost_source").sum().alias("total_cost"),
            pl.col("labor_cost_tf").sum(),
            pl.col("material_cost_tf").sum().alias("part_cost_tf"),
            (
                pl.col("markup_cost_tf").fill_null(0.0)
                + pl.col("handling_cost_tf").fill_null(0.0)
            )
            .sum()
            .alias("extra_cost_tf"),
            pl.col("total_cost_source_tf").sum().alias("total_cost_tf"),
        )
        .with_columns(
            volvo_claim_pk_expr().alias(BillingEntry.claim_pk),
            volvo_invoice_id_expr().alias("invoice_id"),
            pl.col("supplier_site").alias("invoice_site"),
            # 기존 Volvo Invoice PK는 PDF Invoice의 invoice_seg를 사용한다.
            # EV Invoice는 segment 없이 조인되므로 PDF의 Common segment를 사용하고,
            # PHEV는 2026-06-01부터 unified join에서 segment를 제외하므로 Common을 사용한다.
            pl.when(
                pl.col("document_number").is_not_null()
                & (
                    (pl.col("source") == "EV")
                    | (
                        (pl.col("source") == "PHEV")
                        & (pl.col("invoiceDate") >= pl.date(2026, 6, 1))
                    )
                )
            )
            .then(pl.lit("Common"))
            .otherwise(pl.col("invoice_seg"))
            .alias("invoice_segment_for_pk"),
        )
        .with_columns(
            pl.when(pl.col("document_number").is_not_null())
            .then(
                pl.concat_str(
                    [
                        pl.lit(Customer.VOLVO),
                        pl.col("invoice_site"),
                        pl.col("invoice_segment_for_pk").cast(pl.Utf8),
                        pl.col("document_number").cast(pl.Utf8),
                        pl.col("invoiceDate").cast(pl.Utf8),
                    ],
                    separator="-",
                )
            )
            .otherwise(
                pl.concat_str(
                    [pl.lit(Customer.VOLVO), pl.col("invoice_id")],
                    separator="-",
                )
            )
            .alias(BillingEntry.invoice_pk)
        )
    )

    result = (
        aggregated
        .select(
            pl.concat_str(
                [
                    pl.col(BillingEntry.claim_pk),
                    billing_round.cast(pl.Utf8),
                ],
                separator="-",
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
            pl.lit(BillingEntry.DRAFT).alias(BillingEntry.status),
            pl.lit(created_at, dtype=pl.Datetime("us")).alias(
                BillingEntry.created_at
            ),
            pl.lit("Pipeline").alias(BillingEntry.created_by),
            pl.col("currency").alias(BillingEntry.currency_code),
            exchange_rate.alias(BillingEntry.exchange_rate_to_usd),
            pl.col("labor_cost").alias(BillingEntry.labor_cost),
            pl.col("part_cost").alias(BillingEntry.part_cost),
            pl.col("extra_cost").alias(BillingEntry.extra_cost),
            pl.col("total_cost").alias(BillingEntry.total_cost),
            (pl.col("labor_cost") * exchange_rate).alias(BillingEntry.labor_cost_usd),
            (pl.col("part_cost") * exchange_rate).alias(BillingEntry.part_cost_usd),
            (pl.col("extra_cost") * exchange_rate).alias(BillingEntry.extra_cost_usd),
            (pl.col("total_cost") * exchange_rate).alias(BillingEntry.total_cost_usd),
            pl.col("labor_cost_tf").alias(BillingEntry.labor_cost_tf),
            pl.col("part_cost_tf").alias(BillingEntry.part_cost_tf),
            pl.col("extra_cost_tf").alias(BillingEntry.extra_cost_tf),
            pl.col("total_cost_tf").alias(BillingEntry.total_cost_tf),
            (pl.col("labor_cost_tf") * exchange_rate).alias(BillingEntry.labor_cost_tf_usd),
            (pl.col("part_cost_tf") * exchange_rate).alias(BillingEntry.part_cost_tf_usd),
            (pl.col("extra_cost_tf") * exchange_rate).alias(BillingEntry.extra_cost_tf_usd),
            (pl.col("total_cost_tf") * exchange_rate).alias(BillingEntry.total_cost_tf_usd),
        )
        .with_columns(pl.col("^.*cost.*$").round(2))
        .collect()
        .select(BillingEntry.SCHEMA.names())
        .cast(BillingEntry.SCHEMA)
    )

    output_dataset.write_table(sanitize_nan(result))
