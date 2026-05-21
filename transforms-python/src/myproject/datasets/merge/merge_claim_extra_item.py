import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.claim_extra_item import ClaimExtraItem


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.c1700814-b1ca-4d2e-a151-cf2f64a207b9", checks=ClaimExtraItem.checks()
    ),
    fca_dataset=Input("ri.foundry.main.dataset.4753359a-b1d9-43c8-8962-319303e0ac5b"),
    jlr_dataset=Input("ri.foundry.main.dataset.31f5192f-d641-4d48-a9c1-80a8de048148"),
    fca_gsw_dataset=Input("ri.foundry.main.dataset.761943cd-ff81-460d-bbad-42e9aaac244b"),
    pag_dataset=Input("ri.foundry.main.dataset.3dc458c2-a999-4d24-a9f1-d8193a88253c"),
    bmw_dataset=Input("ri.foundry.main.dataset.84b04b6c-29fe-4c1b-a313-736ffada1437"),
    gm_bolt_dataset=Input("ri.foundry.main.dataset.fde7f69e-d600-473d-ad00-c40002f60f3a"),
    gm_vitm_dataset=Input("ri.foundry.main.dataset.0f9c05e1-439b-4801-aef6-5f9f82fce7d7"),
    hkmc_dataset=Input("ri.foundry.main.dataset.f0e98bb6-c496-4d00-b0c0-a1daac8d55df"),
)
def compute(
    output_dataset: LightweightOutput,
    fca_dataset: LightweightInput,
    jlr_dataset: LightweightInput,
    fca_gsw_dataset: LightweightInput,
    pag_dataset: LightweightInput,
    bmw_dataset: LightweightInput,
    gm_bolt_dataset: LightweightInput,
    gm_vitm_dataset: LightweightInput,
    hkmc_dataset: LightweightInput,
) -> None:
    result = pl.concat(
        [
            fca_dataset.polars(),
            jlr_dataset.polars(),
            fca_gsw_dataset.polars(),
            pag_dataset.polars(),
            bmw_dataset.polars(),
            gm_bolt_dataset.polars(),
            gm_vitm_dataset.polars(),
            hkmc_dataset.polars(),
        ],
        how="diagonal_relaxed",
    )
    result = result.cast(ClaimExtraItem.SCHEMA)
    output_dataset.write_table(result)
