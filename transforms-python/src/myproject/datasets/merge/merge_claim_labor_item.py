import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.claim_labor_item import ClaimLaborItem


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.af76f944-d7e3-4349-9d11-8f1267bf60a3", checks=ClaimLaborItem.checks()
    ),
    fca_dataset=Input("ri.foundry.main.dataset.fa1c7c41-07d9-49cd-a0df-8f9eb93c4d49"),
    ford_dataset=Input("ri.foundry.main.dataset.814a0852-e1b0-478f-89b4-580ca1673dbb"),
    jlr_dataset=Input("ri.foundry.main.dataset.008fdc8d-2863-4a08-9b29-9fa0ebf660b6"),
    fca_gsw_dataset=Input("ri.foundry.main.dataset.b37c44e9-67a7-40a2-81e9-06f83613b118"),
    pag_dataset=Input("ri.foundry.main.dataset.f05e2752-7c63-4715-9c05-1404b7633473"),
    bmw_dataset=Input("ri.foundry.main.dataset.a92b0ac3-0a92-4d32-9762-afd32a7f4032"),
    gm_dataset=Input("ri.foundry.main.dataset.1ed42ee2-8e5a-44b9-b14c-7c60f831f981"),
    hkmc_dataset=Input("ri.foundry.main.dataset.0bee6a53-46f8-4bfd-93f0-68c58f0cfdeb"),
    psa_dataset=Input("ri.foundry.main.dataset.5bdeda45-ec8f-424e-bae4-85f445627f29"),
    volvo_dataset=Input("ri.foundry.main.dataset.91bf5954-66eb-4acf-b4fd-a1a310bb543c"),
    rsa_dataset=Input("ri.foundry.main.dataset.1675c5b0-b6d5-43b6-a740-52eba6651d84"),
    vw_dataset=Input(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
        "Datasets/Customers/VW/02. Field Action_Specific/Harmonized/VW Claim Labor Item"
    ),
)
def compute(
    output_dataset: LightweightOutput,
    fca_dataset: LightweightInput,
    ford_dataset: LightweightInput,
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
            ford_dataset.polars(),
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
    result = result.select(ClaimLaborItem.SCHEMA.names())
    output_dataset.write_table(result)
