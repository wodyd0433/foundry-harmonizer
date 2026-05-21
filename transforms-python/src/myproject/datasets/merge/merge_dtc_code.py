import polars as pl
from transforms.api import transform, Input, Output

from myproject.schemas.dtc_code import DtcCode


@transform.using(
    fca_dtc=Input("ri.foundry.main.dataset.89acfc70-e010-4e8b-b513-af8b2667e5a9"),
    ford_dtc=Input("ri.foundry.main.dataset.8f6d91cd-480d-40a7-a79c-e9abe1d412e1"),
    pag_dtc=Input("ri.foundry.main.dataset.0f99d6f2-9959-49f5-8f05-bf3310d014b0"),
    gm_bolt_dtc=Input("ri.foundry.main.dataset.a65d6c9d-a1ab-433c-8026-e3722320fa36"),
    gm_vitm_dtc=Input("ri.foundry.main.dataset.e0022375-2968-4782-87b0-6af5988c274a"),
    hkmc_dtc=Input("ri.foundry.main.dataset.60bc6602-f231-46b7-bc13-244d3cd4ae29"),
    output=Output(
        "ri.foundry.main.dataset.645f70d4-42a0-46a2-9856-e622be40fd04",
        checks=DtcCode.checks(),
    ),
)
def compute(fca_dtc, ford_dtc, pag_dtc, gm_bolt_dtc, gm_vitm_dtc, hkmc_dtc, output):
    fca = fca_dtc.polars(lazy=True).select(DtcCode.SCHEMA.names())
    ford = ford_dtc.polars(lazy=True).select(DtcCode.SCHEMA.names())
    pag = pag_dtc.polars(lazy=True).select(DtcCode.SCHEMA.names())
    gm_bolt = gm_bolt_dtc.polars(lazy=True).select(DtcCode.SCHEMA.names())
    gm_vitm = gm_vitm_dtc.polars(lazy=True).select(DtcCode.SCHEMA.names())
    hkmc = hkmc_dtc.polars(lazy=True).select(DtcCode.SCHEMA.names())

    # Union and deduplicate — FCA first (highest priority), then Ford, PAG, GM fill gaps
    result = pl.concat([fca, ford, pag, gm_bolt, gm_vitm, hkmc]).unique(subset=[DtcCode.code_short], keep="first")

    output.write_table(result)
