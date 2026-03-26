import polars as pl


class ClaimAttachment:
    """Schema for the Claim Attachment object type - one row per file."""

    SCHEMA = pl.Schema(
        {
            "claim_attachment_pk": pl.Utf8,
            "filename": pl.Utf8,
            "media_reference": pl.Utf8,
            "media_item_rid": pl.Utf8,
            "source": pl.Utf8,
            "linked_pks": pl.List(pl.Utf8),
        }
    )
