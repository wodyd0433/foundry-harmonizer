import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.claim_part_item import ClaimPartItem


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.cc97ce1a-a227-4dc0-b9e1-7b4516607bea", checks=ClaimPartItem.checks()
    ),
    fca_dataset=Input("ri.foundry.main.dataset.4899a0c7-5f09-401a-9852-2f0e656eaf26"),
    ford_dataset=Input("ri.foundry.main.dataset.132ea433-428f-49c7-b6f7-768759cea35f"),
    jlr_dataset=Input("ri.foundry.main.dataset.8ea1bf16-ff8e-4e0e-b023-e3d6419e43b6"),
    fca_gsw_dataset=Input("ri.foundry.main.dataset.f1d7ca2a-07f3-437e-a4c6-21fa3507721f"),
    pag_dataset=Input("ri.foundry.main.dataset.4a20fa4a-cf32-41d6-b13f-b672b1ff4bd3"),
    bmw_dataset=Input("ri.foundry.main.dataset.9570d43d-31e1-4079-9917-d2f227e77811"),
    gm_dataset=Input("ri.foundry.main.dataset.7085b332-7a83-4aa2-b262-3998e075d3df"),
    hkmc_dataset=Input("ri.foundry.main.dataset.a6394396-ee6b-4df9-862a-5f15d50067bc"),
    psa_dataset=Input("ri.foundry.main.dataset.4b0f7865-9c89-46a0-a9e4-c905826fb697"),
    volvo_dataset=Input("ri.foundry.main.dataset.0ed32aba-7484-44ca-8329-8cec5f35446d"),
    rsa_dataset=Input("ri.foundry.main.dataset.dcf3e58e-a03d-4e19-a96e-fdef7d8636aa"),
    vw_dataset=Input(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
        "Datasets/Customers/VW/02. Field Action_Specific/Harmonized/VW Claim Part Item"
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
    result = result.select(ClaimPartItem.SCHEMA.names())
    output_dataset.write_table(result)
