"""PSA Invoice — Groups warranty claims by invoice_date + project to produce Invoice objects."""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.invoice import Invoice, InvoiceClaimLink, InvoiceProjectLink
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.8a6310a5-8949-4c60-b888-16097e27fbd5",
        checks=Invoice.checks(),
    ),
    output_link=Output(
        "ri.foundry.main.dataset.0d6dd84c-d53b-4168-843c-5c2557188698",
        checks=InvoiceClaimLink.checks(),
    ),
    output_invoice_project_link=Output(
        "ri.foundry.main.dataset.dd3b239e-fa1f-4555-b0f4-0a7a79fccf48",
        checks=InvoiceProjectLink.checks(),
    ),
    psa_warranty_claim=Input("ri.foundry.main.dataset.f32582a0-5dbd-4ea4-b3c3-7ff9c1481726"),
)
def compute(
    output_dataset: LightweightOutput,
    output_link: LightweightOutput,
    output_invoice_project_link: LightweightOutput,
    psa_warranty_claim: LightweightInput,
):
    claims_df = psa_warranty_claim.polars()
    claims_df = claims_df.filter(pl.col("invoice_id").is_not_null())

    claims_with_pk = claims_df.with_columns(
        (pl.lit(Customer.PSA) + pl.lit("-") + pl.col("invoice_id").fill_null("")).alias("invoice_pk"),
    )

    link_df = claims_with_pk.select(
        pl.col("invoice_pk").alias(InvoiceClaimLink.invoice_pk),
        pl.col("claim_pk").alias(InvoiceClaimLink.claim_pk),
        pl.col("repair_event_pk").alias(InvoiceClaimLink.repair_event_pk),
    )
    output_link.write_table(link_df)

    # Invoice-Project Link (N:M, unique invoice_pk <-> project_pk pairs)
    inv_proj_link = (
        claims_with_pk
        .select(
            pl.col("invoice_pk"),
            (Customer.PSA + pl.lit("-") + pl.col("project").fill_null("")).alias("project_pk"),
        )
        .filter(pl.col("invoice_pk").is_not_null() & pl.col("project_pk").is_not_null())
        .unique()
    )
    output_invoice_project_link.write_table(inv_proj_link)

    invoices = claims_with_pk.group_by("invoice_id", "invoice_pk").agg(
        pl.col("project").drop_nulls().unique().sort().alias("project"),
        pl.concat_str([pl.lit(Customer.PSA), pl.col("project")], separator="-")
        .drop_nulls().unique().sort().alias("project_pk"),
        # 최신 회계일자(accounting_date) 기준: 최근 들어온 Invoice가 상단에 오도록 max 사용
        pl.col("invoice_date").max().alias("invoice_date"),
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
        pl.lit(Customer.PSA).alias(Invoice.customer_id),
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
        (pl.lit(Customer.PSA) + pl.lit(" · ") + pl.col("invoice_id").fill_null("")).alias(Invoice.title),
    )

    output_dataset.write_table(
        result.select(Invoice.SCHEMA.names()).cast(Invoice.SCHEMA)
    )
