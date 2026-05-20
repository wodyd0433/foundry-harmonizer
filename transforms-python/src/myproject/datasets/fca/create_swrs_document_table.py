"""
FCA SWRS Documents — SWRS XLSX media sets (email + manual download + manual upload)
joined to LOP Expense for linked warranty claim PKs.
"""
import logging

import polars as pl
from transforms.api import transform, Input, Output
from transforms.mediasets import MediaSetInput
from myproject.schemas.claim_attachment import ClaimAttachment

log = logging.getLogger(__name__)


def _list_media_items(media_set_input) -> pl.DataFrame:
    df = media_set_input.list_media_items_by_path_with_media_reference().pandas()
    return pl.from_pandas(df).select(
        pl.col("mediaItemRid").alias("media_item_rid"),
        pl.col("path").alias("filename"),
        pl.col("mediaReference").alias("media_reference"),
    )


@transform.using(
    email_media_set=MediaSetInput("ri.mio.main.media-set.25b7700a-c752-442d-aa01-74fc38696a2c"),
    manual_download_media_set=MediaSetInput("ri.mio.main.media-set.e2411fb3-4a7c-4e27-91f2-e01d5953bbde"),
    manual_upload_media_set=MediaSetInput("ri.mio.main.media-set.f619cb4c-cee0-4be5-9020-b0db870bfa58"),
    lop_expense=Input("ri.foundry.main.dataset.ea530fec-9032-4d96-a107-4271ffe7fc01"),
    fca_warranty_claims=Input("ri.foundry.main.dataset.5b89166e-09c8-469f-b507-2bcb59962c9e"),
    output=Output("ri.foundry.main.dataset.992f74e2-f729-4754-b7e7-3ca7a2deea9f", checks=ClaimAttachment.checks()),
)
def create_swrs_document_table(
    email_media_set, manual_download_media_set, manual_upload_media_set,
    lop_expense,
    fca_warranty_claims, output,
):
    # Union media items from all three sources
    swrs_items = pl.concat([
        _list_media_items(email_media_set),
        _list_media_items(manual_download_media_set),
        _list_media_items(manual_upload_media_set),
    ]).unique(subset=["media_item_rid"])

    log.info("Total media items from Email + Manual Download + Manual Upload: %d", swrs_items.height)

    # Get unique (vin, claim_id) per media_item_rid from LOP Expense
    lop_claims = (
        lop_expense.polars()
        .filter(pl.col("media_item_rid").is_not_null() & pl.col("Vin#").is_not_null() & pl.col("Claim#").is_not_null())
        .select(
            "media_item_rid",
            pl.col("Vin#").alias("vin"),
            pl.col("Claim#").alias("claim_id"),
        )
        .unique()
    )

    # Join with FCA Warranty Claims to get repair_event_pk
    wc_df = fca_warranty_claims.polars().select("vin", "claim_id", "claim_pk", "repair_event_pk")

    lop_with_pks = lop_claims.join(wc_df, on=["vin", "claim_id"], how="left")

    # Collect unique repair_event_pks per media_item_rid
    linked = (
        lop_with_pks
        .group_by("media_item_rid")
        .agg(pl.col("repair_event_pk").drop_nulls().unique().alias("linked_pks"))
    )

    docs = swrs_items.join(linked, on="media_item_rid", how="inner")

    result = docs.select(
        pl.col("media_item_rid").alias("claim_attachment_pk"),
        "filename",
        "media_reference",
        "media_item_rid",
        pl.lit("swrs").alias("source"),
        "linked_pks",
    )

    log.info("Output %d SWRS documents", result.height)
    output.write_table(result)
