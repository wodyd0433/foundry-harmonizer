"""VW FG Invoice — VW Claims Initial → Invoice + InvoiceClaimLink + InvoiceProjectLink.

기존 VW FA 패턴 (vw/create_invoice_table.py) 참조: 하나의 transform 에서 3개 출력.
- Invoice: invoice_pk 별 비용 집계
- InvoiceClaimLink: (invoice_pk, claim_pk, repair_event_pk) 매핑
- InvoiceProjectLink: (invoice_pk, project_pk) unique 쌍

invoice_pk = "VW-FG-{project}-{invoice_date}-{note_number}"
  → note_number 가 인보이스 식별자 역할.

엔진: Lightweight (Polars). Rule D-1. 348행.
"""
import polars as pl
from transforms.api import transform, Input, Output

from myproject.datasets.vw.vw_fg import _constants as C
from myproject.schemas.invoice import Invoice, InvoiceClaimLink, InvoiceProjectLink


@transform.using(
    source=Input(C.VW_CLAIMS_INITIAL_RID),
    invoice_out=Output(C.OUTPUT_INVOICE, checks=Invoice.checks("VW FG")),
    invoice_claim_link_out=Output(
        C.OUTPUT_INVOICE_CLAIM_LINK,
        checks=InvoiceClaimLink.checks("VW FG"),
    ),
    invoice_project_link_out=Output(
        C.OUTPUT_INVOICE_PROJECT_LINK,
        checks=InvoiceProjectLink.checks("VW FG"),
    ),
)
def compute(source, invoice_out, invoice_claim_link_out, invoice_project_link_out):
    df = source.polars(lazy=True)

    # 중복 제거 + null 필터 + Credit 인보이스 제외
    df = df.unique().filter(
        pl.col("vin").is_not_null()
        & (pl.col("vin") != "")
        & pl.col("repair_date").is_not_null()
        & (pl.col("invoice_type") == C.DEBIT_INVOICE_TYPE)
    )

    # customer_id 사전 계산 (PK 함수가 pl.col("customer_id") 를 참조)
    df = df.with_columns(C.customer_id_expr().alias("customer_id"))

    # PK 생성
    df = df.with_columns(
        C.claim_pk_expr().alias("claim_pk"),
        C.repair_event_pk_expr().alias("repair_event_pk"),
        C.invoice_pk_expr().alias("invoice_pk"),
        C.project_pk_expr().alias("project_pk"),
    )

    # ── Invoice: invoice_pk 별 집계 ──────────────────────────────────────────
    invoice = df.group_by(Invoice.invoice_pk).agg(
        pl.col("invoice_id").first().alias(Invoice.invoice_id),
        pl.col("customer_id").first().alias(Invoice.customer_id),
        pl.col("project").drop_nulls().unique().sort().alias(Invoice.project),
        pl.col("project_pk").drop_nulls().unique().sort().alias(Invoice.project_pk),
        pl.col("invoice_date").first().alias(Invoice.invoice_date),
        pl.len().cast(pl.Int64).alias(Invoice.claim_count),
        # 비용 합산
        pl.col("material_cost_before_tf").sum().alias(Invoice.part_cost),
        pl.col("labour_cost_before_tf").sum().alias(Invoice.labor_cost),
        pl.col("additional_cost_before_tf").sum().alias(Invoice.extra_cost),
        pl.col("total_cost_before_tf").sum().alias(Invoice.total_cost),
        # USD
        pl.col("material_cost_before_tf_usd").sum().alias(Invoice.part_cost_usd),
        pl.col("labour_cost_before_tf_usd").sum().alias(Invoice.labor_cost_usd),
        pl.col("additional_cost_before_tf_usd").sum().alias(Invoice.extra_cost_usd),
        pl.col("total_cost_before_tf_usd").sum().alias(Invoice.total_cost_usd),
        pl.concat_list(pl.lit(C.CLAIM_CATEGORY)).alias(Invoice.claim_categories),
        # 통화/환율
        pl.col("currency").first().alias(Invoice.currency_code),
        pl.col("exchange_rate").first().alias(Invoice.exchange_rate_to_usd),
        # 기타
        pl.lit(None, dtype=pl.Utf8).first().alias(Invoice.title),
    )

    invoice_out.write_table(
        invoice.select(Invoice.SCHEMA.names()).cast(Invoice.SCHEMA)
    )

    # ── InvoiceClaimLink: (invoice_pk, claim_pk, repair_event_pk) ────────────
    invoice_claim_link = df.select(
        pl.col(InvoiceClaimLink.invoice_pk),
        pl.col(InvoiceClaimLink.claim_pk),
        pl.col(InvoiceClaimLink.repair_event_pk),
    ).unique()

    invoice_claim_link_out.write_table(invoice_claim_link)

    # ── InvoiceProjectLink: (invoice_pk, project_pk) unique ──────────────────
    invoice_project_link = df.select(
        pl.col(InvoiceProjectLink.invoice_pk),
        pl.col(InvoiceProjectLink.project_pk),
    ).unique()

    invoice_project_link_out.write_table(invoice_project_link)
