"""Volvo Invoice — aggregated by invoice date (one row per unique invoiceDate).

Claims sharing the same invoiceDate are grouped into a single invoice.
Currency is USD → exchange_rate_to_usd = 1.0.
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
    volvo_ev=Input("ri.foundry.main.dataset.d5b4aeb3-95c5-4e28-aa56-8e7e6aeb0c3e"),
)
def compute(output_dataset: LightweightOutput, volvo_ev: LightweightInput):
    exchange_rate = pl.lit(1.0)

    result = (
        volvo_ev.polars(lazy=True)
        .filter(pl.col("invoiceDate").is_not_null())
        .group_by("invoiceDate")
        .agg(
            pl.first("document_number"),
            pl.first("currency"),
            (pl.col("labor_cost") * pl.col("tf")).sum().alias("labor_cost"),
            (pl.col("material_cost") * pl.col("tf")).sum().alias("part_cost"),
            ((pl.col("markup_cost").fill_null(0.0) + pl.col("handling_cost").fill_null(0.0)) * pl.col("tf")).sum().alias("extra_cost"),
            (pl.col("total_cost") * pl.col("tf")).sum().alias("total_cost"),
            pl.len().cast(pl.Int64).alias("claim_count"),
        )
        .select(
            pl.concat_str([
                pl.lit(Customer.VOLVO + "-"),
                pl.col("invoiceDate").cast(pl.Utf8),
            ]).alias(Invoice.invoice_pk),
            pl.col("document_number").alias(Invoice.invoice_id),
            pl.lit(Customer.VOLVO).alias(Invoice.customer_id),
            pl.lit(None).cast(pl.Utf8).alias(Invoice.project),
            pl.lit(None).cast(pl.Utf8).alias(Invoice.project_pk),
            pl.col("invoiceDate").alias(Invoice.invoice_date),
            pl.col("claim_count").alias(Invoice.claim_count),
            pl.col("labor_cost").alias(Invoice.labor_cost),
            pl.col("part_cost").alias(Invoice.part_cost),
            pl.col("extra_cost").alias(Invoice.extra_cost),
            pl.col("total_cost").alias(Invoice.total_cost),
            pl.col("currency").alias(Invoice.currency_code),
            exchange_rate.alias(Invoice.exchange_rate_to_usd),
            (pl.col("labor_cost") * exchange_rate).alias(Invoice.labor_cost_usd),
            (pl.col("part_cost") * exchange_rate).alias(Invoice.part_cost_usd),
            (pl.col("extra_cost") * exchange_rate).alias(Invoice.extra_cost_usd),
            (pl.col("total_cost") * exchange_rate).alias(Invoice.total_cost_usd),
            (pl.lit("VOLVO Invoice ") + pl.col("invoiceDate").cast(pl.Utf8)).alias(Invoice.title),
        )
        .collect()
    )

    output_dataset.write_table(result)
