"""Volvo Invoice Claim Link — bridge linking Invoice to Warranty Claim and Repair Event.

One row per claim, linking the invoice_pk to the claim_pk and repair_event_pk.
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.invoice import InvoiceClaimLink


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.6cc2d933-aee3-4d3d-87a3-8a792e4f9fd6",
        checks=InvoiceClaimLink.checks(),
    ),
    volvo_ev=Input("ri.foundry.main.dataset.d5b4aeb3-95c5-4e28-aa56-8e7e6aeb0c3e"),
)
def compute(output_dataset: LightweightOutput, volvo_ev: LightweightInput):
    result = (
        volvo_ev.polars(lazy=True)
        .filter(pl.col("invoiceDate").is_not_null())
        .group_by("vin", "claim_number", "period")
        .agg(
            pl.first("invoiceDate"),
            pl.first("repair_date"),
        )
        .select(
            # invoice_pk: VOLVO-{invoiceDate}
            pl.concat_str([
                pl.lit(Customer.VOLVO + "-"),
                pl.col("invoiceDate").cast(pl.Utf8),
            ]).alias(InvoiceClaimLink.invoice_pk),
            # claim_pk: VOLVO-{vin}-{claim_number}-{period}
            pl.concat_str([
                pl.lit(Customer.VOLVO + "-"),
                pl.col("vin"),
                pl.lit("-"),
                pl.col("claim_number"),
                pl.lit("-"),
                pl.col("period"),
            ]).alias(InvoiceClaimLink.claim_pk),
            # repair_event_pk: VOLVO-{vin}-{repair_date}
            pl.when(pl.col("repair_date").is_not_null())
            .then(pl.concat_str([
                pl.lit(Customer.VOLVO + "-"),
                pl.col("vin"),
                pl.lit("-"),
                pl.col("repair_date").cast(pl.Utf8),
            ]))
            .otherwise(None)
            .alias(InvoiceClaimLink.repair_event_pk),
        )
        .collect()
    )

    output_dataset.write_table(result)
