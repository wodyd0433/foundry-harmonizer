"""PSA Invoice — Groups warranty claims by invoice_date + project to produce Invoice objects."""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.invoice import Invoice, InvoiceClaimLink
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
    psa_warranty_claim=Input("ri.foundry.main.dataset.f32582a0-5dbd-4ea4-b3c3-7ff9c1481726"),
)
def compute(
    output_dataset: LightweightOutput,
    output_link: LightweightOutput,
    psa_warranty_claim: LightweightInput,
):
    claims_df = psa_warranty_claim.polars()
    claims_df = claims_df.filter(pl.col("invoice_date").is_not_null())

    claims_with_pk = claims_df.with_columns(
        (pl.lit(Customer.PSA) + pl.lit("-") + pl.col("project").fill_null("") + pl.lit("-") + pl.col("invoice_date").cast(pl.Utf8)).alias("invoice_pk"),
    )

    link_df = claims_with_pk.select(
        pl.col("invoice_pk").alias(InvoiceClaimLink.invoice_pk),
        pl.col("claim_pk").alias(InvoiceClaimLink.claim_pk),
        pl.col("repair_event_pk").alias(InvoiceClaimLink.repair_event_pk),
    )
    output_link.write_table(link_df)

    invoices = claims_with_pk.group_by("invoice_date", "project", "invoice_pk").agg(
        pl.col("invoice_id").first().alias("invoice_id"),
        pl.len().cast(pl.Int64).alias("claim_count"),
        pl.col("labor_cost").sum().alias("labor_cost"),
        pl.col("part_cost").sum().alias("part_cost"),
        pl.col("extra_cost").sum().alias("extra_cost"),
        pl.col("total_cost").sum().alias("total_cost"),
        pl.col("currency_code").drop_nulls().mode().first().alias("currency_code"),
        pl.col("exchange_rate_to_usd").mean().alias("exchange_rate_to_usd"),
        pl.col("labor_cost_usd").sum().alias("labor_cost_usd"),
        pl.col("part_cost_usd").sum().alias("part_cost_usd"),
        pl.col("extra_cost_usd").sum().alias("extra_cost_usd"),
        pl.col("total_cost_usd").sum().alias("total_cost_usd"),
    )

    result = invoices.select(
        pl.col("invoice_pk").alias(Invoice.invoice_pk),
        pl.col("invoice_id").alias(Invoice.invoice_id),
        pl.lit(Customer.PSA).alias(Invoice.customer_id),
        pl.col("project").alias(Invoice.project),
        (pl.lit(Customer.PSA) + pl.lit("-") + pl.col("project")).alias(Invoice.project_pk),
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
        (pl.lit(Customer.PSA) + pl.lit(" Invoice ") + pl.col("project").fill_null("") + pl.lit(" ") + pl.col("invoice_date").cast(pl.Utf8)).alias(Invoice.title),
    )

    output_dataset.write_table(result)
