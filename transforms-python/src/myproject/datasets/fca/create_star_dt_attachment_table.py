"""
Join STAR DT Notifications to Repair Events on exact VIN + mileage match,
producing rows in the Claim Attachment schema.
"""
import logging

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

log = logging.getLogger(__name__)


@transform.using(
    output=Output("ri.foundry.main.dataset.2f0f8767-1b06-480a-bb80-ac567660d172"),
    star_dt=Input("ri.foundry.main.dataset.55528c52-2b2c-431d-ba1d-5b409c96f739"),
    repair_events=Input("ri.foundry.main.dataset.916bb95a-0658-4ec6-91c2-299b081e3f8c"),
)
def compute(output: LightweightOutput, star_dt: LightweightInput, repair_events: LightweightInput) -> None:
    notifications = star_dt.polars()
    re_df = repair_events.polars().filter(pl.col("project") == "DT")

    log.info("STAR DT notifications: %d rows, DT Repair Events: %d rows", len(notifications), len(re_df))

    # Cast mileage string (may contain commas) to int for exact match
    notifications = notifications.with_columns(
        pl.col("mileage").str.replace_all(",", "").cast(pl.Int64, strict=False).alias("mileage_long")
    )

    matched = notifications.join(
        re_df.select("vin", "mileage", "repair_event_pk"),
        left_on=["vin", "mileage_long"],
        right_on=["vin", "mileage"],
        how="inner",
    )
    log.info("Matched %d STAR DT emails to Repair Events", len(matched))

    # Group by email to collect all matched repair event PKs into a single linked_pks array
    attachments = (
        matched.group_by("email_id", "media_reference")
        .agg(pl.col("repair_event_pk").alias("linked_pks"))
        .select(
            pl.col("email_id").alias("claim_attachment_pk"),
            pl.lit("STAR DT Notification").alias("filename"),
            pl.col("media_reference"),
            pl.col("email_id").alias("media_item_rid"),
            pl.lit("star_dt").alias("source"),
            pl.col("linked_pks"),
        )
    )

    log.info("Writing %d STAR DT claim attachments", len(attachments))
    output.write_table(attachments)
