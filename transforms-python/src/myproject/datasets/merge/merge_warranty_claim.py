import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.warranty_claim import WarrantyClaim


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.2a81761b-38d7-4f71-9a7c-c2a778bc8d9d", checks=WarrantyClaim.checks()
    ),
    fca_dataset=Input("ri.foundry.main.dataset.5b89166e-09c8-469f-b507-2bcb59962c9e"),
    ford_dataset=Input("ri.foundry.main.dataset.3e261f0c-354d-471f-82be-129b4cb454d4"),
    jlr_dataset=Input("ri.foundry.main.dataset.b6938b84-01bb-4e32-a575-94cae12f777e"),
    fca_gsw_dataset=Input("ri.foundry.main.dataset.f8e3d108-d407-4ca3-8fc5-74807d552c04"),
    pag_dataset=Input("ri.foundry.main.dataset.7292073b-61db-47c8-bdac-41c2e9af1ece"),
    bmw_dataset=Input("ri.foundry.main.dataset.4e06b41b-3688-4430-b6e3-8757cb3b473c"),
    gm_dataset=Input("ri.foundry.main.dataset.8233b34d-27d7-41f1-8641-12ddd8961b9d"),
    hkmc_dataset=Input("ri.foundry.main.dataset.99a4936b-9c88-4a72-9b95-9b55a36303b9"),
    psa_dataset=Input("ri.foundry.main.dataset.f32582a0-5dbd-4ea4-b3c3-7ff9c1481726"),
    volvo_dataset=Input("ri.foundry.main.dataset.083dea00-52a5-42a4-81b3-090dca391efd"),
    rsa_dataset=Input("ri.foundry.main.dataset.98f41c8e-ae6c-4eb9-a666-141990f13501"),
    vw_dataset=Input(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
        "Datasets/Customers/VW/02. Field Action_Specific/Harmonized/VW Warranty Claim"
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
        how="diagonal",
    )
    result = result.cast(WarrantyClaim.SCHEMA).select(WarrantyClaim.SCHEMA.names())
    output_dataset.write_table(result)
