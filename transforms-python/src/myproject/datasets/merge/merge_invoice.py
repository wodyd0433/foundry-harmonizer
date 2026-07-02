import polars as pl
from ..shared import sanitize_nan
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.invoice import Invoice


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.6da62128-0253-4c98-908b-64df7014d9e9", checks=Invoice.checks(),
    ),
    fca_dataset=Input("ri.foundry.main.dataset.84d65926-2211-4456-ac42-adc2831b2fa4"),
    ford_dataset=Input("ri.foundry.main.dataset.67225c25-c409-44b6-8367-d88603376426"),
    jlr_dataset=Input("ri.foundry.main.dataset.3d22479b-36e0-4cab-b6de-07dc9cc53c51"),
    fca_gsw_dataset=Input("ri.foundry.main.dataset.227802fb-a874-4cdb-8a03-07db66b8ad68"),
    pag_dataset=Input("ri.foundry.main.dataset.5eedaef2-3d25-4fbb-a45e-921237d7940f"),
    bmw_dataset=Input("ri.foundry.main.dataset.73a120d9-b0d6-428f-8729-4e3f4055ded8"),
    gm_dataset=Input("ri.foundry.main.dataset.5fd1defc-a17b-48e7-be4d-f199ee7229fd"),
    hkmc_dataset=Input("ri.foundry.main.dataset.608e0a92-0eb3-47f3-9807-ca6b06340d02"),
    psa_dataset=Input("ri.foundry.main.dataset.8a6310a5-8949-4c60-b888-16097e27fbd5"),
    volvo_dataset=Input("ri.foundry.main.dataset.39cf538a-e53d-4b0a-8d52-4886fd929f19"),
    rsa_dataset=Input("ri.foundry.main.dataset.f8f7ddab-6bb8-4d96-9e35-7be5091e614f"),
    vw_dataset=Input(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
        "Datasets/Customers/VW/02. Field Action_Specific/Harmonized/VW Invoice"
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
    result = result.select(Invoice.SCHEMA.names()).cast(Invoice.SCHEMA)
    output_dataset.write_table(sanitize_nan(result))
