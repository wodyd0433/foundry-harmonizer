import polars as pl
from ..shared import sanitize_nan
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.claim_attachment import ClaimAttachment


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.849a1b5d-f36b-4e29-84c7-1bfdbd553ca5", checks=ClaimAttachment.checks(),
    ),
    fca_vsr_attachments=Input("ri.foundry.main.dataset.fd4b29a7-a492-4eae-99c0-9977a96ead0a"),
    fca_swrs_attachments=Input("ri.foundry.main.dataset.992f74e2-f729-4754-b7e7-3ca7a2deea9f"),
    fca_swrs_notification_attachments=Input("ri.foundry.main.dataset.b4f562a4-265c-40a6-bc40-4b82146621e9"),
    fca_star_ru_attachments=Input("ri.foundry.main.dataset.dbf112d6-ffa9-4498-bb78-00585fc22fc9"),
    fca_star_dt_attachments=Input("ri.foundry.main.dataset.2f0f8767-1b06-480a-bb80-ac567660d172"),
    pag_attachments=Input("ri.foundry.main.dataset.7a6ce21d-9061-4853-bc9f-b7e2189a1fcd"),
    volvo_attachments=Input("ri.foundry.main.dataset.bd873957-031b-4b1b-a977-b2d525ff3429"),
)
def compute(
    output_dataset: LightweightOutput,
    fca_vsr_attachments: LightweightInput,
    fca_swrs_attachments: LightweightInput,
    fca_swrs_notification_attachments: LightweightInput,
    fca_star_ru_attachments: LightweightInput,
    fca_star_dt_attachments: LightweightInput,
    pag_attachments: LightweightInput,
    volvo_attachments: LightweightInput,
) -> None:
    result = pl.concat(
        [
            fca_vsr_attachments.polars(),
            fca_swrs_attachments.polars(),
            fca_swrs_notification_attachments.polars(),
            fca_star_ru_attachments.polars(),
            fca_star_dt_attachments.polars(),
            pag_attachments.polars(),
            volvo_attachments.polars(),
        ],
        how="diagonal",
    )
    result = result.select(ClaimAttachment.SCHEMA.names()).cast(ClaimAttachment.SCHEMA)
    output_dataset.write_table(sanitize_nan(result))
