"""Merge all customer-specific Invoice-Project Links into a single dataset.

Pattern follows merge_invoice_claim_link.py.
Currently only Volvo produces an Invoice-Project link; other customers can be added here.
"""

import polars as pl
from ..shared import sanitize_nan
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.a5c222c9-89ad-4d52-9c65-dcfb9121e2f5",
    ),
    volvo_link=Input("ri.foundry.main.dataset.c822b89c-3c24-406c-9afe-6b4d073c53b3"),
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
    result = result.select("invoice_pk", "project_pk").unique()
    output_dataset.write_table(sanitize_nan(result))
