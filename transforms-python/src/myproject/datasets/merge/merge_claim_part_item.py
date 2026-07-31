import polars as pl
from ..shared import sanitize_nan
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.claim_part_item import ClaimPartItem
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.cc97ce1a-a227-4dc0-b9e1-7b4516607bea", checks=ClaimPartItem.checks(),
    ),
    fca_dataset=Input("ri.foundry.main.dataset.4899a0c7-5f09-401a-9852-2f0e656eaf26", checks=ClaimPartItem.checks(prefix=Customer.FCA)),
    ford_dataset=Input("ri.foundry.main.dataset.132ea433-428f-49c7-b6f7-768759cea35f", checks=ClaimPartItem.checks(prefix=Customer.FORD)),
    jlr_dataset=Input("ri.foundry.main.dataset.8ea1bf16-ff8e-4e0e-b023-e3d6419e43b6", checks=ClaimPartItem.checks(prefix=Customer.JLR)),
    fca_gsw_dataset=Input("ri.foundry.main.dataset.f1d7ca2a-07f3-437e-a4c6-21fa3507721f", checks=ClaimPartItem.checks(prefix=Customer.FCA + " GSW")),
    pag_dataset=Input("ri.foundry.main.dataset.4a20fa4a-cf32-41d6-b13f-b672b1ff4bd3", checks=ClaimPartItem.checks(prefix=Customer.PAG)),
    bmw_dataset=Input("ri.foundry.main.dataset.814fbf1f-c2ad-41c6-88e5-bd2d5bf74acb", checks=ClaimPartItem.checks(prefix=Customer.BMW)),
    gm_dataset=Input("ri.foundry.main.dataset.7085b332-7a83-4aa2-b262-3998e075d3df", checks=ClaimPartItem.checks(prefix=Customer.GM)),
    hkmc_dataset=Input("ri.foundry.main.dataset.a6394396-ee6b-4df9-862a-5f15d50067bc", checks=ClaimPartItem.checks(prefix=Customer.HKMC)),
    psa_dataset=Input("ri.foundry.main.dataset.4b0f7865-9c89-46a0-a9e4-c905826fb697", checks=ClaimPartItem.checks(prefix=Customer.PSA)),
    volvo_dataset=Input("ri.foundry.main.dataset.0ed32aba-7484-44ca-8329-8cec5f35446d", checks=ClaimPartItem.checks(prefix=Customer.VOLVO)),
    rsa_dataset=Input("ri.foundry.main.dataset.dcf3e58e-a03d-4e19-a96e-fdef7d8636aa", checks=ClaimPartItem.checks(prefix=Customer.RSA)),
    vw_dataset=Input("ri.foundry.main.dataset.178b8b2a-bc9d-4bea-b3d7-a81ff28f59ea", checks=ClaimPartItem.checks(prefix=Customer.VW)),
    vw_fg_dataset=Input("ri.foundry.main.dataset.0e4147a9-60a6-40ef-926b-5dbd9cac9059", checks=ClaimPartItem.checks(prefix=Customer.VW + " FG")),
    audi_fg_dataset=Input("ri.foundry.main.dataset.7c0a9d1d-91a7-4e3d-8714-65afcccb8f7c", checks=ClaimPartItem.checks(prefix=Customer.AUDI + " FG")),
    vw_fa_dataset=Input("ri.foundry.main.dataset.3f4e2d15-d1dd-4c0b-85ff-6a3d42a7f0bb", checks=ClaimPartItem.checks(prefix=Customer.VW + " FA")),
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
    vw_fg_dataset: LightweightInput,
    audi_fg_dataset: LightweightInput,
    vw_fa_dataset: LightweightInput,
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
            vw_fg_dataset.polars(),
            audi_fg_dataset.polars(),
            vw_fa_dataset.polars(),
        ],
        how="diagonal",
    )
    result = result.select(ClaimPartItem.SCHEMA.names()).cast(ClaimPartItem.SCHEMA)
    output_dataset.write_table(sanitize_nan(result))
