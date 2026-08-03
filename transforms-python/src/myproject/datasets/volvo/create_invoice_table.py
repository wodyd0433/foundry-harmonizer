"""Volvo Invoice — Groups warranty claims by invoice_date to produce Invoice objects.

Claims sharing the same invoice_date are grouped into a single invoice.
Also produces:
  - Invoice-Claim link table (one row per claim)
  - Invoice-Project link table (N:M, unique invoice_pk ↔ project_pk pairs)

PDF Invoice 데이터셋과 조인하여 spec_site_join을 site 코드로 매핑 후
invoice_pk를 VOLVO-{site}-{invoice_seg}-{document_number}-{invoice_date} 형식으로 생성.
PDF 매칭 안 됨: VOLVO-{invoice_id}
(invoice_id = WA/OC-period-{PHEV|EV}, warranty table에서 매핑 적용).
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.invoice import Invoice, InvoiceClaimLink, InvoiceProjectLink

# spec_site_join → site 코드 매핑
SITE_MAPPING = {
    "27556": "OC",
    "30676": "WA",
}


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.39cf538a-e53d-4b0a-8d52-4886fd929f19",
        checks=Invoice.checks(),
    ),
    output_link=Output(
        "ri.foundry.main.dataset.6cc2d933-aee3-4d3d-87a3-8a792e4f9fd6",
        checks=InvoiceClaimLink.checks(),
    ),
    output_invoice_project_link=Output(
        "ri.foundry.main.dataset.c822b89c-3c24-406c-9afe-6b4d073c53b3",
        checks=InvoiceProjectLink.checks(),
    ),
    volvo_warranty_claim=Input("ri.foundry.main.dataset.083dea00-52a5-42a4-81b3-090dca391efd"),
    pdf_invoice=Input("ri.foundry.main.dataset.9d411212-88b1-44fe-bfef-6ac8947eb557"),
)
def compute(
    output_dataset: LightweightOutput,
    output_link: LightweightOutput,
    output_invoice_project_link: LightweightOutput,
    volvo_warranty_claim: LightweightInput,
    pdf_invoice: LightweightInput,
):
    claims_df = volvo_warranty_claim.polars()
    claims_df = claims_df.filter(pl.col("invoice_id").is_not_null())

    # PDF Invoice에서 document_number, spec_site_join 추출 및 site 코드 매핑
    pdf_df = pdf_invoice.polars()
    pdf_df = (
        pdf_df
        .select("document_number", "spec_site_join", "invoice_seg")
        .unique(subset=["document_number"])
        .with_columns(
            pl.col("spec_site_join")
            .replace(SITE_MAPPING)
            .alias("site")
        )
        .select("document_number", "site", "invoice_seg")
    )

    # invoice_id = document_number 기준 left join
    claims_df = claims_df.join(
        pdf_df,
        left_on="invoice_id",
        right_on="document_number",
        how="left",
    )

    # invoice_pk:
    #   PDF 매칭 됨 (site 존재): VOLVO-{site}-{invoice_seg}-{document_number}-{invoice_date}
    #   PDF 매칭 안 됨 (site=null): VOLVO-{invoice_id}
    #     (invoice_id = WA/OC-period-{PHEV|EV})
    claims_with_pk = claims_df.with_columns(
        pl.when(pl.col("site").is_not_null())
        .then(
            pl.lit(Customer.VOLVO)
            + pl.lit("-")
            + pl.col("site")
            + pl.lit("-")
            + pl.col("invoice_seg").cast(pl.Utf8)
            + pl.lit("-")
            + pl.col("invoice_id").cast(pl.Utf8)
            + pl.lit("-")
            + pl.col("invoice_date").cast(pl.Utf8)
        )
        .otherwise(
            pl.lit(Customer.VOLVO)
            + pl.lit("-")
            + pl.col("invoice_id").cast(pl.Utf8)
        )
        .alias("invoice_pk"),
    )

    # Invoice Claim Link (one row per claim)
    link_df = claims_with_pk.select(
        pl.col("invoice_pk").alias(InvoiceClaimLink.invoice_pk),
        pl.col("claim_pk").alias(InvoiceClaimLink.claim_pk),
        pl.col("repair_event_pk").alias(InvoiceClaimLink.repair_event_pk),
    )
    output_link.write_table(link_df)

    # Invoice-Project Link (N:M, unique invoice_pk ↔ project_pk pairs)
    invoice_project_link_df = (
        claims_with_pk
        .select(
            pl.col("invoice_pk"),
            (pl.lit(Customer.VOLVO) + pl.lit("-") + pl.col("project")).alias("project_pk"),
        )
        .filter(pl.col("invoice_pk").is_not_null() & pl.col("project_pk").is_not_null())
        .unique()
    )
    output_invoice_project_link.write_table(invoice_project_link_df)

    # Invoice (aggregated by invoice_date)
    invoices = claims_with_pk.group_by("invoice_date", "invoice_pk").agg(
        pl.col("invoice_id").first().alias("invoice_id"),
        pl.col("project").drop_nulls().unique().sort().alias("project"),
        pl.concat_str([pl.lit(Customer.VOLVO), pl.col("project")], separator="-")
        .drop_nulls().unique().sort().alias("project_pk"),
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
        pl.lit(Customer.VOLVO).alias(Invoice.customer_id),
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
        (pl.lit("VOLVO Invoice ") + pl.col("invoice_date").cast(pl.Utf8)).alias(Invoice.title),
    )

    result = result.with_columns(pl.col("^.*cost.*$").round(2))
    output_dataset.write_table(
        result.select(Invoice.SCHEMA.names()).cast(Invoice.SCHEMA)
    )
