"""
FCA SWRS Documents — SWRS XLSX media sets (automated + pre-TF) joined to LOP Expense
for linked warranty claim PKs.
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
    swrs_media_set=MediaSetInput("ri.mio.main.media-set.72f1a68c-09bc-48f5-8f8e-73eac916bf77"),
    pre_tf_media_set=MediaSetInput("ri.mio.main.media-set.f619cb4c-cee0-4be5-9020-b0db870bfa58"),
    lop_expense=Input("ri.foundry.main.dataset.60bff02d-aaeb-49d0-bc9f-d7f00cfd1edb"),
    fca_warranty_claims=Input("ri.foundry.main.dataset.5b89166e-09c8-469f-b507-2bcb59962c9e"),
    output=Output("ri.foundry.main.dataset.992f74e2-f729-4754-b7e7-3ca7a2deea9f", checks=ClaimAttachment.checks()),
)
def create_swrs_document_table(swrs_media_set, pre_tf_media_set, lop_expense, fca_warranty_claims, output):
    # Union media items from both the automated SWRS and pre-TF SWRS media sets
    swrs_items = pl.concat([
        _list_media_items(swrs_media_set),
        _list_media_items(pre_tf_media_set),
    ]).unique(subset=["media_item_rid"])

    log.info("Total media items from SWRS + Pre-TF: %d", swrs_items.height)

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
