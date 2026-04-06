"""
FCA SWRS Notification Attachments — links SWRS debit notification emails to repair events.

Join chain:
  SWRS Notification (case_number + billing_cycle)
  → Detailed Cost Recovery (case_number + Billing_Cycle → Debit_#)
  → FCA Warranty Claim (invoice_id = Debit_# → repair_event_pk)
"""
import logging

import polars as pl
from transforms.api import transform, Input, Output
from myproject.schemas.claim_attachment import ClaimAttachment

log = logging.getLogger(__name__)


@transform.using(
    swrs_notification=Input("ri.foundry.main.dataset.3f7a40fd-b718-429d-8317-5f50de7520b2"),
    detailed_cost_recovery=Input("ri.foundry.main.dataset.243c801b-3372-42e4-bfb3-2d8cf86c4275"),
    fca_warranty_claims=Input("ri.foundry.main.dataset.5b89166e-09c8-469f-b507-2bcb59962c9e"),
    output=Output(
        "ri.foundry.main.dataset.b4f562a4-265c-40a6-bc40-4b82146621e9",
        checks=ClaimAttachment.checks(),
    ),
)
def create_swrs_notification_attachment(swrs_notification, detailed_cost_recovery, fca_warranty_claims, output):
    # Only process notifications with a media reference
    notifications = swrs_notification.polars().filter(
        pl.col("media_item_rid").is_not_null() & pl.col("media_reference").is_not_null()
    )
    log.info("Processing %d SWRS notifications with media references", notifications.height)

    # Detailed Cost Recovery: unique (case_number, Billing_Cycle) → Debit_#
    dcr = (
        detailed_cost_recovery.polars()
        .select(
            pl.col("case_number"),
            pl.col("Billing_Cycle").alias("billing_cycle"),
            pl.col("Debit_#").alias("debit_number"),
        )
        .filter(
            pl.col("case_number").is_not_null()
            & pl.col("billing_cycle").is_not_null()
            & pl.col("debit_number").is_not_null()
        )
        .unique()
    )

    # FCA Warranty Claims: unique invoice_id → repair_event_pk
    wc_df = (
        fca_warranty_claims.polars()
        .select("invoice_id", "repair_event_pk")
        .filter(pl.col("invoice_id").is_not_null() & pl.col("repair_event_pk").is_not_null())
        .unique()
    )

    # Join: notification → DCR on case_number + billing_cycle → Debit_#
    notification_debits = notifications.join(
        dcr,
        on=["case_number", "billing_cycle"],
        how="left",
    )

    # Join: Debit_# → warranty claim invoice_id → repair_event_pk
    notification_claims = notification_debits.join(
        wc_df,
        left_on="debit_number",
        right_on="invoice_id",
        how="left",
    )

    # Collect unique repair_event_pks per notification email
    linked_pks = (
        notification_claims
        .group_by("email_id")
        .agg(pl.col("repair_event_pk").drop_nulls().unique().alias("linked_pks"))
    )

    result = (
        notifications
        .join(linked_pks, on="email_id", how="left")
        .select(
            pl.col("email_id").alias("claim_attachment_pk"),
            pl.format("SWRS {} debit notification", pl.col("case_number")).alias("filename"),
            "media_reference",
            "media_item_rid",
            pl.lit("swrs_notification").alias("source"),
            "linked_pks",
        )
    )

    log.info("Output %d SWRS notification attachments", result.height)
    output.write_table(result)
