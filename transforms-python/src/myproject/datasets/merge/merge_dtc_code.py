import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.dtc_code import DtcCode


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.645f70d4-42a0-46a2-9856-e622be40fd04", checks=DtcCode.checks(),
    ),
    fca_dtc=Input("ri.foundry.main.dataset.89acfc70-e010-4e8b-b513-af8b2667e5a9"),
    ford_dtc=Input("ri.foundry.main.dataset.8f6d91cd-480d-40a7-a79c-e9abe1d412e1"),
    pag_dtc=Input("ri.foundry.main.dataset.0f99d6f2-9959-49f5-8f05-bf3310d014b0"),
    gm_dtc=Input("ri.foundry.main.dataset.43529774-3fc8-41ff-9718-11c7cbe403c8"),
    hkmc_dtc=Input("ri.foundry.main.dataset.60bc6602-f231-46b7-bc13-244d3cd4ae29"),
    psa_dtc=Input("ri.foundry.main.dataset.00f54b34-ff2a-484c-8c82-779280f4fa30"),
)
def compute(
    output_dataset: LightweightOutput,
    fca_dtc: LightweightInput,
    ford_dtc: LightweightInput,
    pag_dtc: LightweightInput,
    gm_dtc: LightweightInput,
    hkmc_dtc: LightweightInput,
    psa_dtc: LightweightInput,
) -> None:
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

    output_dataset.write_table(result)
