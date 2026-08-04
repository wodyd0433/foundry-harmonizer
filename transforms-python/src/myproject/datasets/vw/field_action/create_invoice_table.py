"""VW FA Invoice — 전표(Belastungsnummer) 단위 (category="Action").

FA Warranty Claim 을 invoice_pk(= {customer_id}-{invoice_id(Belastungsnummer)}-Action)
단위로 집계 → 1 invoice(전표) = N claim. ClaimGuard 최상위 진입 그레인.

FS 대비 차이:
  - invoice_id = 실제 전표번호(Belastungsnummer). invoice_pk 에 날짜 미포함(불변).
  - invoice_date = 외부 CS 값(후행) → 현재 null. FS 는 project+합성날짜로 invoice 를 묶었음.
  - 비용은 Warranty Claim 의 협의 TF 적용액(*_cost_tf)을 합산 (FS 동일).
"""
import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ....schemas.invoice import Invoice, InvoiceClaimLink, InvoiceProjectLink
from . import _constants as C


@transform.using(
    output_dataset=Output(C.OUTPUT_INVOICE, checks=Invoice.checks()),
    output_link=Output(C.OUTPUT_INVOICE_CLAIM_LINK, checks=InvoiceClaimLink.checks()),
    output_invoice_project_link=Output(C.OUTPUT_INVOICE_PROJECT_LINK, checks=InvoiceProjectLink.checks()),
    vw_warranty_claim=Input(C.OUTPUT_WARRANTY_CLAIM),
)
def compute(
    output_dataset: LightweightOutput,
    output_link: LightweightOutput,
    output_invoice_project_link: LightweightOutput,
    vw_warranty_claim: LightweightInput,
) -> None:
    claims_df = vw_warranty_claim.polars()

    # invoice_pk = {customer_id}-{invoice_id}-Action (날짜 미포함; invoice_date 가 null 이어도 생성)
    claims_with_pk = claims_df.filter(
        pl.col("invoice_id").is_not_null() & pl.col("project").is_not_null()
    ).with_columns(C.invoice_pk_expr().alias("invoice_pk"))

    # ─── Invoice ↔ Claim Link (claim 1건 = 1행) ──────────────────────────
    link_df = claims_with_pk.select(
        pl.col("invoice_pk").alias(InvoiceClaimLink.invoice_pk),
        pl.col("claim_pk").alias(InvoiceClaimLink.claim_pk),
        pl.col("repair_event_pk").alias(InvoiceClaimLink.repair_event_pk),
    )
    output_link.write_table(link_df)

    # ─── Invoice ↔ Project Link (N:M; 한 전표가 여러 project 포함 가능) ──────
    inv_proj_link = (
        claims_with_pk.select(
            pl.col("invoice_pk"),
            (pl.col("customer_id") + pl.lit("-") + pl.col("project").fill_null("")).alias("project_pk"),
        )
        .filter(pl.col("invoice_pk").is_not_null() & pl.col("project_pk").is_not_null())
        .unique()
    )
    output_invoice_project_link.write_table(inv_proj_link)

    # ─── Invoice (전표 단위 집계, 1 invoice = N claim) ───────────────────────
    invoices = claims_with_pk.group_by("invoice_pk").agg(
        pl.col("customer_id").first().alias("customer_id"),
        pl.col("project").drop_nulls().unique().sort().alias("project"),
        pl.concat_str([pl.col("customer_id"), pl.col("project")], separator="-")
        .drop_nulls().unique().sort().alias("project_pk"),
        pl.col("invoice_date").first().alias("invoice_date"),  # WC.invoice_date 승계(현재 C.INVOICE_DATE)
        pl.col("invoice_id").first().alias("invoice_id"),
        pl.len().cast(pl.Int64).alias("claim_count"),
        pl.col("labor_cost_tf").sum().alias("labor_cost"),
        pl.col("part_cost_tf").sum().alias("part_cost"),
        pl.col("extra_cost_tf").sum().alias("extra_cost"),
        pl.col("total_cost_tf").sum().alias("total_cost"),
        pl.col("currency_code").drop_nulls().mode().first().alias("currency_code"),
        pl.col("exchange_rate_to_usd").mean().alias("exchange_rate_to_usd"),
        pl.col("labor_cost_usd_tf").sum().alias("labor_cost_usd"),
        pl.col("part_cost_usd_tf").sum().alias("part_cost_usd"),
        pl.col("extra_cost_usd_tf").sum().alias("extra_cost_usd"),
        pl.col("total_cost_usd_tf").sum().alias("total_cost_usd"),
        pl.col("claim_category").drop_nulls().unique().sort().alias("claim_categories"),
    )

    result = invoices.select(
        pl.col("invoice_pk").alias(Invoice.invoice_pk),
        pl.col("invoice_id").alias(Invoice.invoice_id),
        pl.col("customer_id").alias(Invoice.customer_id),
        pl.col("project").alias(Invoice.project),
        pl.col("project_pk").alias(Invoice.project_pk),
        pl.col("invoice_date").alias(Invoice.invoice_date),
        pl.col("claim_count").alias(Invoice.claim_count),
        pl.col("labor_cost").alias(Invoice.labor_cost),
        pl.col("part_cost").alias(Invoice.part_cost),
        pl.col("extra_cost").alias(Invoice.extra_cost),
        pl.col("total_cost").alias(Invoice.total_cost),
        pl.col("currency_code").alias(Invoice.currency_code),
        pl.col("exchange_rate_to_usd").alias(Invoice.exchange_rate_to_usd),
        pl.col("labor_cost_usd").alias(Invoice.labor_cost_usd),
        pl.col("part_cost_usd").alias(Invoice.part_cost_usd),
        pl.col("extra_cost_usd").alias(Invoice.extra_cost_usd),
        pl.col("total_cost_usd").alias(Invoice.total_cost_usd),
        pl.col("claim_categories").alias(Invoice.claim_categories),
        (pl.lit("VW FA Invoice ") + pl.col("invoice_id")).alias(Invoice.title),
    )
    output_dataset.write_table(
        result.select(Invoice.SCHEMA.names()).cast(Invoice.SCHEMA)
    )
