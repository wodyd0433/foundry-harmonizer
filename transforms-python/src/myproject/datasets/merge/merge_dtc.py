import polars as pl
from ..shared import sanitize_nan
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.dtc import Dtc
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.e585aa55-02c7-4d7e-8470-6d7890cbc277", checks=Dtc.checks(),
    ),
    pag_dataset=Input("ri.foundry.main.dataset.121bc4bc-b8bb-4083-bda0-fdaa4b7c07da", checks=Dtc.checks(prefix=Customer.PAG)),
    volvo_dataset=Input("ri.foundry.main.dataset.c8302421-2700-463b-825d-b6aba06aa098", checks=Dtc.checks(prefix=Customer.VOLVO)),
)
def compute(
    output_dataset: LightweightOutput,
    pag_dataset: LightweightInput,
    volvo_dataset: LightweightInput,
) -> None:
    result = pl.concat(
        [
            pag_dataset.polars(),
            volvo_dataset.polars(),
        ],
        how="diagonal",
    )
    result = result.select(Dtc.SCHEMA.names()).cast(Dtc.SCHEMA)
    output_dataset.write_table(sanitize_nan(result))
