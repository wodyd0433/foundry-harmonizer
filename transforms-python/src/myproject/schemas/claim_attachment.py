"""Claim Attachment 데이터셋의 스키마와 검증 계약."""

import polars as pl
from transforms import expectations as E
from transforms.api import Check

from myproject.schemas._checks import check_label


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

    PRIMARY_KEY = "claim_attachment_pk"

    (
        claim_attachment_pk,
        filename,
        media_reference,
        media_item_rid,
        source,
        linked_pks,
    ) = SCHEMA.names()

    @classmethod
    def checks(cls, prefix: str = "") -> list[Check]:
        label = check_label(prefix)
        return [
            Check(E.primary_key(cls.PRIMARY_KEY), f"{label}Primary key", on_error="FAIL"),
            Check(E.col(cls.filename).non_null(), f"{label}Filename not null", on_error="WARN"),
            Check(
                E.col(cls.media_reference).non_null(),
                f"{label}Media reference not null",
                on_error="WARN",
            ),
            Check(E.col(cls.source).non_null(), f"{label}Source not null", on_error="FAIL"),
        ]
