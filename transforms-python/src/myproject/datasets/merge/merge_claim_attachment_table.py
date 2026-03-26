"""
Merge Claim Attachment table - unions FCA Claim Attachments (and future OEM sources)
into a single backing dataset for the Ontology.
"""
import polars as pl
from transforms.api import transform, Input, Output
from myproject.schemas.claim_attachment import ClaimAttachment


@transform.using(
    fca_claim_attachments=Input("ri.foundry.main.dataset.fd4b29a7-a492-4eae-99c0-9977a96ead0a"),
    output=Output("ri.foundry.main.dataset.849a1b5d-f36b-4e29-84c7-1bfdbd553ca5"),
)
def merge_claim_attachment_table(fca_claim_attachments, output):
    result = pl.concat([fca_claim_attachments.polars()]).select(ClaimAttachment.SCHEMA.names())
    output.write_table(result)
