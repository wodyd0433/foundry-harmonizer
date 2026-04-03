"""
Join STAR RU Notifications to Repair Events on exact VIN + odometer match,
producing rows in the Claim Attachment schema.
"""
import logging

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

log = logging.getLogger(__name__)


@transform.using(
    output=Output("ri.foundry.main.dataset.dbf112d6-ffa9-4498-bb78-00585fc22fc9"),
    star_ru=Input("ri.foundry.main.dataset.5088ad63-b472-42e8-9ad6-01c67c804637"),
    repair_events=Input("ri.foundry.main.dataset.916bb95a-0658-4ec6-91c2-299b081e3f8c"),
)
def compute(output: LightweightOutput, star_ru: LightweightInput, repair_events: LightweightInput) -> None:
    notifications = star_ru.polars()
    re_df = repair_events.polars().filter(pl.col("project") == "RU")

    log.info("STAR RU notifications: %d rows, RU Repair Events: %d rows", len(notifications), len(re_df))

    # Cast odometer string to int for exact match on mileage
    notifications = notifications.with_columns(
        pl.col("odometer").cast(pl.Int64, strict=False).alias("mileage_long")
    )

    matched = notifications.join(
        re_df.select("vin", "mileage", "repair_event_pk"),
        left_on=["vin", "mileage_long"],
        right_on=["vin", "mileage"],
        how="inner",
    )
    log.info("Matched %d STAR RU emails to Repair Events", len(matched))

    # Group by email to collect all matched repair event PKs into a single linked_pks array
    attachments = (
        matched.group_by("email_id", "media_reference")
        .agg(pl.col("repair_event_pk").alias("linked_pks"))
        .select(
            pl.col("email_id").alias("claim_attachment_pk"),
            pl.lit("STAR RU Notification").alias("filename"),
            pl.col("media_reference"),
            pl.col("email_id").alias("media_item_rid"),
            pl.lit("star_ru").alias("source"),
            pl.col("linked_pks"),
        )
    )

    log.info("Writing %d STAR RU claim attachments", len(attachments))
    output.write_table(attachments)
