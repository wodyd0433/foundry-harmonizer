"""VW Invoice — VW 원천에는 인보이스 번호/일자가 없어, 다른 제조사와 **동일한 공식**
(``customer + project + invoice_date``)으로 합성 인보이스를 생성한다.

invoice_date 는 상위 ``VW Warranty Claim`` (``vw/create_warranty_table.py``) 에서
**2026-02-23 으로 하드코딩**되어 전파된 값을 그대로 사용한다. 따라서
invoice_pk = ``VW-{project}-2026-02-23`` 이며, VW invoice 는 project 당 1개
(MEB_VW, Invalid_VW)로 묶인다.

ClaimGuard 는 Invoice 객체를 최상위 진입 그레인으로 사용하므로, VW Invoice 가 없으면
VW 가 ClaimGuard 에서 0 건으로 표시된다.

[그레인 / 키]
  - invoice_pk   = ``VW-{project}-{invoice_date}`` (= ``VW-{project}-2026-02-23``)
  - invoice_id   = invoice_pk  (합성; 원천 인보이스 번호 없음)
  - invoice_date = 상위 VW Warranty Claim 에서 전파된 하드코딩 값(2026-02-23)

[Cost] 다른 제조사와 동일하게 Warranty Claim 의 post-TF 컬럼(``*_cost_tf`` /
``*_cost_usd_tf``)을 invoice 비용으로 합산.

[출력]
  - VW Invoice            : project+invoice_date 단위 1행 (project당 1개)
  - VW Invoice Claim Link : claim 1건 = 1행 (claim_pk FK, ~22,944)
"""

import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ...schemas.customer import Customer
from ...schemas.invoice import Invoice, InvoiceClaimLink

_VW_HARMONIZED_DIR = (
    "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
    "Datasets/Customers/VW/02. Field Action_Specific/Harmonized/"
)


@transform.using(
    output_dataset=Output(
        _VW_HARMONIZED_DIR + "VW Invoice",
        checks=Invoice.checks(),
    ),
    output_link=Output(
        _VW_HARMONIZED_DIR + "VW Invoice Claim Link",
        checks=InvoiceClaimLink.checks(),
    ),
    vw_warranty_claim=Input("ri.foundry.main.dataset.2627055c-0676-423d-bfa3-c519573dfbea"),
)
def compute(
    output_dataset: LightweightOutput,
    output_link: LightweightOutput,
    vw_warranty_claim: LightweightInput,
) -> None:
    claims_df = vw_warranty_claim.polars()

    # invoice_pk = VW-{project}-{invoice_date}
    # (invoice_date 는 VW Warranty Claim 상단에서 2026-02-23 으로 하드코딩되어 전파됨)
    claims_with_pk = claims_df.filter(
        pl.col("invoice_date").is_not_null() & pl.col("project").is_not_null()
    ).with_columns(
        (
            pl.lit(Customer.VW)
            + pl.lit("-")
            + pl.col("project")
            + pl.lit("-")
            + pl.col("invoice_date").cast(pl.Utf8)
        ).alias("invoice_pk"),
    )

    # ─── Invoice ↔ Claim Link (claim 1건 = 1행) ──────────────────────────
    link_df = claims_with_pk.select(
        pl.col("invoice_pk").alias(InvoiceClaimLink.invoice_pk),
        pl.col("claim_pk").alias(InvoiceClaimLink.claim_pk),
        pl.col("repair_event_pk").alias(InvoiceClaimLink.repair_event_pk),
    )
    output_link.write_table(link_df)

    # ─── Invoice (project + invoice_date 단위 집계, 1 invoice = N repair event/claim) ───
    invoices = claims_with_pk.group_by("invoice_pk").agg(
        pl.col("project").first().alias("project"),
        pl.col("invoice_date").first().alias("invoice_date"),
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
    )

    result = invoices.select(
        pl.col("invoice_pk").alias(Invoice.invoice_pk),
        pl.col("invoice_pk").alias(Invoice.invoice_id),
        pl.lit(Customer.VW).alias(Invoice.customer_id),
        pl.col("project").alias(Invoice.project),
        (pl.lit(Customer.VW) + pl.lit("-") + pl.col("project")).alias(Invoice.project_pk),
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
        (
            pl.lit("VW Invoice ")
            + pl.col("project")
            + pl.lit(" ")
            + pl.col("invoice_date").cast(pl.Utf8)
        ).alias(Invoice.title),
    )

    output_dataset.write_table(result)
