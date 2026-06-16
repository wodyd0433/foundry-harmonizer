import polars as pl
from transforms.api import transform, Input, Output

from myproject.schemas.dtc_code import DtcCode


@transform.using(
    fca_dtc=Input("ri.foundry.main.dataset.89acfc70-e010-4e8b-b513-af8b2667e5a9"),
    ford_dtc=Input("ri.foundry.main.dataset.8f6d91cd-480d-40a7-a79c-e9abe1d412e1"),
    pag_dtc=Input("ri.foundry.main.dataset.0f99d6f2-9959-49f5-8f05-bf3310d014b0"),
    gm_dtc=Input("ri.foundry.main.dataset.43529774-3fc8-41ff-9718-11c7cbe403c8"),
    hkmc_dtc=Input("ri.foundry.main.dataset.60bc6602-f231-46b7-bc13-244d3cd4ae29"),
    psa_dtc=Input("/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/PSA/Harmonized/PSA DTC Code"),
    output=Output(
        "ri.foundry.main.dataset.645f70d4-42a0-46a2-9856-e622be40fd04",
        checks=DtcCode.checks(),
    ),
)
def compute(fca_dtc, ford_dtc, pag_dtc, gm_dtc, hkmc_dtc, psa_dtc, output):
    fca = fca_dtc.polars(lazy=True).select(DtcCode.SCHEMA.names())
    ford = ford_dtc.polars(lazy=True).select(DtcCode.SCHEMA.names())
    pag = pag_dtc.polars(lazy=True).select(DtcCode.SCHEMA.names())
    gm = gm_dtc.polars(lazy=True).select(DtcCode.SCHEMA.names())
    hkmc = hkmc_dtc.polars(lazy=True).select(DtcCode.SCHEMA.names())
    psa = psa_dtc.polars(lazy=True).select(DtcCode.SCHEMA.names())

    # Union and deduplicate — FCA first (highest priority), then Ford, PAG, GM fill gaps
    result = (
        pl.concat([fca, ford, pag, gm, hkmc, psa])
        .unique(subset=[DtcCode.code_short], keep="first")
    )

    output.write_table(result)
