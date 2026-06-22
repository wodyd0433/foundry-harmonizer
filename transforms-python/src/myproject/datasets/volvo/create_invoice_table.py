"""Volvo Invoice — Groups warranty claims by invoice_date to produce Invoice objects.

Claims sharing the same invoice_date are grouped into a single invoice.
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.invoice import Invoice


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.39cf538a-e53d-4b0a-8d52-4886fd929f19",
        checks=Invoice.checks(),
    ),
    volvo_warranty_claim=Input("ri.foundry.main.dataset.083dea00-52a5-42a4-81b3-090dca391efd"),
)
def compute(output_dataset: LightweightOutput, volvo_warranty_claim: LightweightInput):
    claims_df = volvo_warranty_claim.polars()
    claims_df = claims_df.filter(pl.col("invoice_date").is_not_null())

    claims_with_pk = claims_df.with_columns(
        (pl.lit(Customer.VOLVO) + pl.lit("-") + pl.col("invoice_date").cast(pl.Utf8)).alias("invoice_pk"),
    )

    invoices = claims_with_pk.group_by("invoice_date", "invoice_pk").agg(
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
        pl.lit(Customer.VOLVO).alias(Invoice.customer_id),
        pl.lit(None).cast(pl.Utf8).alias(Invoice.project),
        pl.lit(None).cast(pl.Utf8).alias(Invoice.project_pk),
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
        (pl.lit("VOLVO Invoice ") + pl.col("invoice_date").cast(pl.Utf8)).alias(Invoice.title),
    )

    output_dataset.write_table(result)
