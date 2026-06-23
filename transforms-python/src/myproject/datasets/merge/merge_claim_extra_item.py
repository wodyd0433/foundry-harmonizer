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
    bmw_dataset=Input("ri.foundry.main.dataset.6e7cc1c5-2c8e-4fcd-8a23-a4a427ffc021"),
    gm_dataset=Input("ri.foundry.main.dataset.a7a7914c-7dd2-4c39-b379-a84e00888a76"),
    hkmc_dataset=Input("ri.foundry.main.dataset.f0e98bb6-c496-4d00-b0c0-a1daac8d55df"),
    psa_dataset=Input("ri.foundry.main.dataset.1d43854e-8723-4b9c-aa54-9ece12b5ff96"),
    volvo_dataset=Input("ri.foundry.main.dataset.39d6e458-b070-4c9e-8ad9-c79bdcf640d3"),
    rsa_dataset=Input("ri.foundry.main.dataset.ceddf59a-ba03-425c-82d2-9a310ce00e8a"),
    vw_dataset=Input(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
        "Datasets/Customers/VW/02. Field Action_Specific/Harmonized/VW Claim Extra Item"
    ),
)
def compute(
    output_dataset: LightweightOutput,
    fca_dataset: LightweightInput,
    jlr_dataset: LightweightInput,
    fca_gsw_dataset: LightweightInput,
    pag_dataset: LightweightInput,
    bmw_dataset: LightweightInput,
    gm_dataset: LightweightInput,
    hkmc_dataset: LightweightInput,
    psa_dataset: LightweightInput,
    volvo_dataset: LightweightInput,
    rsa_dataset: LightweightInput,
    vw_dataset: LightweightInput,
) -> None:
    result = pl.concat(
        [
            fca_dataset.polars(),
            jlr_dataset.polars(),
            fca_gsw_dataset.polars(),
            pag_dataset.polars(),
            bmw_dataset.polars(),
            gm_dataset.polars(),
            hkmc_dataset.polars(),
            psa_dataset.polars(),
            volvo_dataset.polars(),
            rsa_dataset.polars(),
            vw_dataset.polars(),
        ],
        how="diagonal_relaxed",
    )
    result = result.cast(ClaimExtraItem.SCHEMA)
    output_dataset.write_table(result)
