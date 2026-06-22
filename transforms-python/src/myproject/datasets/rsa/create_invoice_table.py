"""RSA Invoice — Groups warranty claims by invoice_date + project to produce Invoice objects."""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.invoice import Invoice, InvoiceClaimLink
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.f8f7ddab-6bb8-4d96-9e35-7be5091e614f",
        checks=Invoice.checks(),
    ),
    output_link=Output("ri.foundry.main.dataset.2ae5e93d-7411-4798-ad56-6495b09912e7",
        checks=InvoiceClaimLink.checks(),
    ),
    rsa_warranty_claim=Input("ri.foundry.main.dataset.98f41c8e-ae6c-4eb9-a666-141990f13501"),
)
def compute(
    output_dataset: LightweightOutput,
    output_link: LightweightOutput,
    rsa_warranty_claim: LightweightInput,
):
    claims_df = rsa_warranty_claim.polars()
    claims_df = claims_df.filter(pl.col("invoice_date").is_not_null())

    claims_with_pk = claims_df.with_columns(
        (
            pl.lit(Customer.RSA)
            + pl.lit("-")
            + pl.col("project").fill_null("")
            + pl.lit("-")
            + pl.col("invoice_date").cast(pl.Utf8)
        ).alias("invoice_pk"),
    )

    # -----------------------------------------------------------
    # 1. Invoice ↔ Claim link table
    # -----------------------------------------------------------
    link_df = claims_with_pk.select(
        pl.col("invoice_pk").alias(InvoiceClaimLink.invoice_pk),
        pl.col("claim_pk").alias(InvoiceClaimLink.claim_pk),
        pl.col("repair_event_pk").alias(InvoiceClaimLink.repair_event_pk),
    )
    output_link.write_table(link_df)

    # -----------------------------------------------------------
    # 2. Invoice aggregation
    # -----------------------------------------------------------
    invoices = claims_with_pk.group_by("invoice_date", "project", "invoice_pk").agg(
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
    )

    result = invoices.select(
        pl.col("invoice_pk").alias(Invoice.invoice_pk),
        pl.col("invoice_id").alias(Invoice.invoice_id),
        pl.lit(Customer.RSA).alias(Invoice.customer_id),
        pl.col("project").alias(Invoice.project),
        (pl.lit(Customer.RSA) + pl.lit("-") + pl.col("project")).alias(Invoice.project_pk),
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
            pl.lit(Customer.RSA)
            + pl.lit(" Invoice ")
            + pl.col("project").fill_null("")
            + pl.lit(" ")
            + pl.col("invoice_date").cast(pl.Utf8)
        ).alias(Invoice.title),
    )

    output_dataset.write_table(result)
