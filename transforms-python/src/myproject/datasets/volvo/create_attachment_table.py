"""Volvo Claim Attachment — two attachment rows per claim (invoice + aeki source files).

Each claim can have up to two attached files:
  1. Invoice file (media_item_rid_invoice, source="invoice")
  2. AEKI raw data file (media_item_rid_aeki, source="aeki")

Both attachments link to the same claim_pk and repair_event_pk.
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.claim_attachment import ClaimAttachment


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.bd873957-031b-4b1b-a977-b2d525ff3429",
        checks=ClaimAttachment.checks(),
    ),
    volvo_ev=Input("ri.foundry.main.dataset.d5b4aeb3-95c5-4e28-aa56-8e7e6aeb0c3e"),
)
def compute(output_dataset: LightweightOutput, volvo_ev: LightweightInput):
    df = volvo_ev.polars(lazy=True)

    # Build linked_pks: [claim_pk, repair_event_pk]
    claim_pk_expr = pl.concat_str([pl.lit(Customer.VOLVO + "-"), pl.col("vin"), pl.lit("-"), pl.col("claim_number"), pl.lit("-"), pl.col("period")])
    repair_event_pk_expr = pl.concat_str([pl.lit(Customer.VOLVO + "-"), pl.col("vin"), pl.lit("-"), pl.col("repair_date").cast(pl.Utf8)])

    base = df.with_columns(
        pl.concat_list([claim_pk_expr, repair_event_pk_expr]).alias("_linked_pks"),
    )

    # Attachment 1: Invoice
    invoice_att = (
        base.filter(pl.col("media_item_rid_invoice").is_not_null())
        .select(
            pl.col("media_item_rid_invoice").alias(ClaimAttachment.claim_attachment_pk),
            pl.col("filename_invoice").alias(ClaimAttachment.filename),
            pl.col("media_item_rid_invoice").alias(ClaimAttachment.media_reference),
            pl.col("media_item_rid_invoice").alias(ClaimAttachment.media_item_rid),
            pl.lit("invoice").alias(ClaimAttachment.source),
            pl.col("_linked_pks").alias(ClaimAttachment.linked_pks),
        )
    )

    # Attachment 2: AEKI
    aeki_att = (
        base.filter(pl.col("media_item_rid_aeki").is_not_null())
        .select(
            pl.col("media_item_rid_aeki").alias(ClaimAttachment.claim_attachment_pk),
            pl.col("filename_aeki").alias(ClaimAttachment.filename),
            pl.col("media_item_rid_aeki").alias(ClaimAttachment.media_reference),
            pl.col("media_item_rid_aeki").alias(ClaimAttachment.media_item_rid),
            pl.lit("aeki").alias(ClaimAttachment.source),
            pl.col("_linked_pks").alias(ClaimAttachment.linked_pks),
        )
    )

    # Union both attachment types and deduplicate by PK
    result = pl.concat([invoice_att, aeki_att]).unique(subset=[ClaimAttachment.claim_attachment_pk]).collect()

    output_dataset.write_table(result)
