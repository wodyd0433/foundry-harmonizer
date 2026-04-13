"""
FCA Documents — PDF media set joined to Vehicle Report for linked_pks.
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
    pdf_media_set=MediaSetInput("ri.mio.main.media-set.f1402d35-566b-482c-b9e3-148c0378a1d7"),
    fca_vehicle_report=Input("ri.foundry.main.dataset.5bb980da-1a49-415d-8225-1a1c5c72546c"),
    output=Output("ri.foundry.main.dataset.fd4b29a7-a492-4eae-99c0-9977a96ead0a", checks=ClaimAttachment.checks()),
)
def create_fca_document_table(pdf_media_set, fca_vehicle_report, output):
    pdf_items = _list_media_items(pdf_media_set)

    vr_df = (
        fca_vehicle_report.polars()
        .select("media_item_rid", "vehicle_report_pk", "related_repair_event_pk")
        .unique(subset=["media_item_rid"])
    )

    docs = pdf_items.join(vr_df, on="media_item_rid", how="inner")

    # Build linked_pks: vehicle_report_pk + related_repair_event_pk (when present)
    result = docs.with_columns(
        pl.concat_list(
            pl.col("vehicle_report_pk").cast(pl.Utf8).fill_null("").map_elements(
                lambda v: [v] if v else [], return_dtype=pl.List(pl.Utf8)
            ),
            pl.col("related_repair_event_pk").cast(pl.Utf8).fill_null("").map_elements(
                lambda v: [v] if v else [], return_dtype=pl.List(pl.Utf8)
            ),
        ).alias("linked_pks"),
    ).select(
        pl.col("media_item_rid").alias("claim_attachment_pk"),
        "filename",
        "media_reference",
        "media_item_rid",
        pl.lit("vsr").alias("source"),
        "linked_pks",
    )

    log.info("Output %d documents", result.height)
    output.write_table(result)
