import polars as pl
from transforms.api import transform, Input, Output

from myproject.schemas.dtc_code import DtcCode


@transform.using(
    ford_dtc=Input("ri.foundry.main.dataset.8f6d91cd-480d-40a7-a79c-e9abe1d412e1"),
    pag_dtc=Input("ri.foundry.main.dataset.0f99d6f2-9959-49f5-8f05-bf3310d014b0"),
    output=Output(
        "ri.foundry.main.dataset.645f70d4-42a0-46a2-9856-e622be40fd04",
        checks=DtcCode.checks(),
    ),
)
def compute(ford_dtc, pag_dtc, output):
    ford = ford_dtc.polars(lazy=True).select(DtcCode.SCHEMA.names())
    pag = pag_dtc.polars(lazy=True).select(DtcCode.SCHEMA.names())

    # Union and deduplicate — Ford takes priority on conflicts
    result = pl.concat([ford, pag]).unique(subset=[DtcCode.code_short], keep="first")

    output.write_table(result)
