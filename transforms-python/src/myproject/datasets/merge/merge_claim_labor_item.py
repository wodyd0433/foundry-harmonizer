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
    bmw_dataset=Input("ri.foundry.main.dataset.ed3c1303-7a88-452b-b1fe-d8ec35696285"),
    gm_bolt_dataset=Input("ri.foundry.main.dataset.f0ee9e43-31ff-4ac3-8e13-1379423a03a0"),
    gm_vitm_dataset=Input("ri.foundry.main.dataset.028a4e73-3e3e-41a7-9707-d7f4ee175517"),
    hkmc_dataset=Input("ri.foundry.main.dataset.0bee6a53-46f8-4bfd-93f0-68c58f0cfdeb"),
)
def compute(
    output_dataset: LightweightOutput,
    fca_dataset: LightweightInput,
    ford_dataset: LightweightInput,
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
            ford_dataset.polars(),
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
    result = result.select(ClaimLaborItem.SCHEMA.names())
    output_dataset.write_table(result)
