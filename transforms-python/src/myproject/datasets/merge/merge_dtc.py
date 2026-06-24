import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.dtc import Dtc


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.e585aa55-02c7-4d7e-8470-6d7890cbc277", checks=Dtc.checks(),
    ),
    pag_dtc=Input("ri.foundry.main.dataset.121bc4bc-b8bb-4083-bda0-fdaa4b7c07da"),
    volvo_dtc=Input("ri.foundry.main.dataset.c8302421-2700-463b-825d-b6aba06aa098"),
)
def compute(
    output_dataset: LightweightOutput,
    pag_dtc: LightweightInput,
    volvo_dtc: LightweightInput,
) -> None:
    pag = pag_dtc.polars(lazy=True).select(Dtc.SCHEMA.names())
    volvo = volvo_dtc.polars(lazy=True).select(Dtc.SCHEMA.names())

    result = pl.concat([pag, volvo]).unique(subset=[Dtc.dtc_pk], keep="first")

    output_dataset.write_table(result)
