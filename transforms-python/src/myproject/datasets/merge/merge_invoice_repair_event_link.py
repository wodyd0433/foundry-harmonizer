"""Invoice Repair Event Link — Deduplicated bridge from Invoice to Repair Event."""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.fd4a5bc2-1c77-4c82-8aa1-fe308500612b",
    ),
    invoice_claim_link=Input("ri.foundry.main.dataset.1c85ab39-8b01-43b5-9f29-6c52eb2e645e"),
)
def compute(
    output_dataset: LightweightOutput,
    invoice_claim_link: LightweightInput,
):
    df = invoice_claim_link.polars()

    # Deduplicate to unique (invoice_pk, repair_event_pk) pairs
    result = (
        df.select("invoice_pk", "repair_event_pk")
        .filter(pl.col("repair_event_pk").is_not_null())
        .unique()
    )

    output_dataset.write_table(result)
