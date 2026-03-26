import polars as pl
from transforms.api import Check
from transforms import expectations as E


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

    (
        claim_attachment_pk,
        filename,
        media_reference,
        media_item_rid,
        source,
        linked_pks,
    ) = SCHEMA.names()

    @staticmethod
    def checks() -> list[Check]:
        return [
            Check(E.primary_key("claim_attachment_pk"), "Primary key", on_error="FAIL"),
            Check(E.col("filename").non_null(), "Filename not null", on_error="WARN"),
            Check(E.col("media_reference").non_null(), "Media reference not null", on_error="WARN"),
            Check(E.col("source").non_null(), "Source not null", on_error="FAIL"),
        ]
