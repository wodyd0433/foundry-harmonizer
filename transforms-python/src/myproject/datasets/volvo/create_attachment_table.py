"""Volvo Claim Attachment — two attachment rows per claim (invoice + source files).

Each claim can have up to two attached files:
  1. Invoice file (media_item_rid_invoice, source="invoice")
  2. Source data file (media_item_rid_source, source="source")
     - EV: AEKI raw data file
     - PHEV: Spec document file

Both attachments link to the same claim_pk and repair_event_pk.
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.claim_attachment import ClaimAttachment
from ._claim_contract import volvo_claim_pk_expr
from ._union_ev_phev import union_ev_phev


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.bd873957-031b-4b1b-a977-b2d525ff3429",
        checks=ClaimAttachment.checks(),
    ),
    volvo_ev=Input("ri.foundry.main.dataset.d5b4aeb3-95c5-4e28-aa56-8e7e6aeb0c3e"),
    volvo_phev=Input("ri.foundry.main.dataset.2bd7cda5-ffc1-4e4e-8bf4-e7ea5e77a4cf"),
)
def compute(output_dataset: LightweightOutput, volvo_ev: LightweightInput, volvo_phev: LightweightInput):
    unified = union_ev_phev(volvo_ev, volvo_phev)

    # Build linked_pks: [claim_pk, repair_event_pk]
    claim_pk_expr = volvo_claim_pk_expr()
    repair_event_pk_expr = pl.concat_str([pl.lit(Customer.VOLVO + "-"), pl.col("vin"), pl.lit("-"), pl.col("repair_date").cast(pl.Utf8)])

    base = unified.with_columns(
        pl.concat_list([claim_pk_expr, repair_event_pk_expr]).alias("_linked_pks"),
    )

    # Attachment 1: Invoice
    invoice_att = (
        base.filter(pl.col("media_item_rid_invoice").is_not_null())
        .select(
            pl.col("media_item_rid_invoice").alias(ClaimAttachment.claim_attachment_pk),
            pl.col("filename_invoice").alias(ClaimAttachment.filename),
            pl.col("media_reference_invoice").alias(ClaimAttachment.media_reference),
            pl.col("media_item_rid_invoice").alias(ClaimAttachment.media_item_rid),
            pl.lit("invoice").alias(ClaimAttachment.source),
            pl.col("_linked_pks").alias(ClaimAttachment.linked_pks),
        )
    )

    # Attachment 2: Source (AEKI for EV, Spec for PHEV)
    source_att = (
        base.filter(pl.col("media_item_rid_source").is_not_null())
        .select(
            pl.col("media_item_rid_source").alias(ClaimAttachment.claim_attachment_pk),
            pl.col("filename_source").alias(ClaimAttachment.filename),
            pl.col("media_reference_source").alias(ClaimAttachment.media_reference),
            pl.col("media_item_rid_source").alias(ClaimAttachment.media_item_rid),
            pl.lit("source").alias(ClaimAttachment.source),
            pl.col("_linked_pks").alias(ClaimAttachment.linked_pks),
        )
    )

    # One file row can link to multiple part-grain claims and one repair event.
    result = (
        pl.concat([invoice_att, source_att])
        .explode(ClaimAttachment.linked_pks)
        .group_by(ClaimAttachment.claim_attachment_pk, maintain_order=True)
        .agg(
            pl.first(ClaimAttachment.filename),
            pl.first(ClaimAttachment.media_reference),
            pl.first(ClaimAttachment.media_item_rid),
            pl.first(ClaimAttachment.source),
            pl.col(ClaimAttachment.linked_pks)
            .drop_nulls()
            .unique()
            .sort()
            .alias(ClaimAttachment.linked_pks),
        )
        .select(ClaimAttachment.SCHEMA.names())
        .collect()
    )

    output_dataset.write_table(result)
