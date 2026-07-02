import polars as pl
from ..shared import sanitize_nan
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
) -> None:
    df = invoice_claim_link.polars()

    # Deduplicate to unique (invoice_pk, repair_event_pk) pairs
    # null invoice_pk / repair_event_pk 모두 제거:
    # - null invoice_pk: BMW 등 일부 고객사에서 invoice와 연결되지 않은 repair event 발생
    #   → downstream PK check (InvoiceValidationAggregate.checks()) 실패 원인
    result = (
        df.select("invoice_pk", "repair_event_pk")
        .filter(
            pl.col("repair_event_pk").is_not_null()
            & pl.col("invoice_pk").is_not_null()
        )
        .unique()
    )

    output_dataset.write_table(sanitize_nan(result))
