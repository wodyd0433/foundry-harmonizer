import polars as pl
from ..shared import sanitize_nan
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.dtc_code import DtcCode
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.645f70d4-42a0-46a2-9856-e622be40fd04", checks=DtcCode.checks(),
    ),
    fca_dataset=Input("ri.foundry.main.dataset.89acfc70-e010-4e8b-b513-af8b2667e5a9", checks=DtcCode.checks(prefix=Customer.FCA)),
    ford_dataset=Input("ri.foundry.main.dataset.8f6d91cd-480d-40a7-a79c-e9abe1d412e1", checks=DtcCode.checks(prefix=Customer.FORD)),
    pag_dataset=Input("ri.foundry.main.dataset.0f99d6f2-9959-49f5-8f05-bf3310d014b0", checks=DtcCode.checks(prefix=Customer.PAG)),
    gm_dataset=Input("ri.foundry.main.dataset.43529774-3fc8-41ff-9718-11c7cbe403c8", checks=DtcCode.checks(prefix=Customer.GM)),
    hkmc_dataset=Input("ri.foundry.main.dataset.60bc6602-f231-46b7-bc13-244d3cd4ae29", checks=DtcCode.checks(prefix=Customer.HKMC)),
    psa_dataset=Input("ri.foundry.main.dataset.00f54b34-ff2a-484c-8c82-779280f4fa30", checks=DtcCode.checks(prefix=Customer.PSA)),
)
def compute(
    output_dataset: LightweightOutput,
    fca_dataset: LightweightInput,
    ford_dataset: LightweightInput,
    pag_dataset: LightweightInput,
    gm_dataset: LightweightInput,
    hkmc_dataset: LightweightInput,
    psa_dataset: LightweightInput,
) -> None:
    result = pl.concat(
        [
            fca_dataset.polars(),
            ford_dataset.polars(),
            pag_dataset.polars(),
            gm_dataset.polars(),
            hkmc_dataset.polars(),
            psa_dataset.polars(),
        ],
        how="diagonal",
    )
    result = result.select(DtcCode.SCHEMA.names()).cast(DtcCode.SCHEMA)
    result = result.unique(subset=[DtcCode.code_short], keep="first")
    output_dataset.write_table(sanitize_nan(result))
