"""Merge all customer-specific Invoice-Project Links into a single dataset.

Pattern follows merge_invoice_claim_link.py.
Currently only Volvo produces an Invoice-Project link; other customers can be added here.
"""

import polars as pl
from ..shared import sanitize_nan
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.invoice import InvoiceProjectLink
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.a5c222c9-89ad-4d52-9c65-dcfb9121e2f5",
        checks=InvoiceProjectLink.checks(),
    ),
    volvo_link=Input(
        "ri.foundry.main.dataset.c822b89c-3c24-406c-9afe-6b4d073c53b3",
        checks=InvoiceProjectLink.checks(prefix=Customer.VOLVO),
    ),
)
def compute(
    output_dataset: LightweightOutput,
    volvo_link: LightweightInput,
) -> None:
    result = pl.concat(
        [
            volvo_link.polars(),
        ],
        how="diagonal",
    )
    result = result.select(InvoiceProjectLink.SCHEMA.names()).cast(InvoiceProjectLink.SCHEMA)
    result = result.unique()
    output_dataset.write_table(sanitize_nan(result))
