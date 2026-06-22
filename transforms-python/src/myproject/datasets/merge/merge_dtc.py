"""Merge DTC tables from all customers into a single unified DTC dataset."""

import polars as pl
from transforms.api import transform, Input, Output

from myproject.schemas.dtc import Dtc


@transform.using(
    pag_dtc=Input("ri.foundry.main.dataset.121bc4bc-b8bb-4083-bda0-fdaa4b7c07da"),
    output=Output(
        "ri.foundry.main.dataset.e585aa55-02c7-4d7e-8470-6d7890cbc277",
        checks=Dtc.checks(),
    ),
)
def compute(pag_dtc, output):
    pag = pag_dtc.polars(lazy=True).select(Dtc.SCHEMA.names())

    result = pl.concat([pag]).unique(subset=[Dtc.dtc_pk], keep="first")

    output.write_table(result)
