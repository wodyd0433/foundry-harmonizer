import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.master_table import MasterTable


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.cda676e7-9cf1-4665-8a25-3a87cdff7982",
        checks=MasterTable.checks(),
    ),
    fca_dataset=Input("ri.foundry.main.dataset.1d37051a-6765-4d4a-b4d3-4b42d6d613a7"),
    jlr_dataset=Input("ri.foundry.main.dataset.de73a14b-6359-4d5d-95b7-47252b3e262d"),
    fca_gsw_dataset=Input("ri.foundry.main.dataset.13af73e3-fbc2-4511-ae70-ad988d3fe824"),
    pag_dataset=Input("ri.foundry.main.dataset.fad7875b-958c-4228-9895-5a6b96c9d8cc"),
    bmw_dataset=Input("ri.foundry.main.dataset.f993957d-e0ba-4800-bdbf-8340f4c37156"),
    volvo_dataset=Input("ri.foundry.main.dataset.71f3033c-e10c-476c-8d9b-72dd05b66aa2"),
    psa_dataset=Input(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing"
        "/Datasets/Customers/PSA/Harmonized/PSA Master Table"
    ),
    rsa_dataset=Input("ri.foundry.main.dataset.390b543f-bf1a-4972-a55b-4683512a26e3"),
    # Ford Master Table — covers both 48V and C727 projects (already
    # unified via `ford_tft_unified` before Ford Warranty Claim is built).
    ford_dataset=Input(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing"
        "/Datasets/Customers/Ford/48V/Harmonized/Ford Master Table"
    ),
)
def compute(
    output_dataset: LightweightOutput,
    fca_dataset: LightweightInput,
    jlr_dataset: LightweightInput,
    fca_gsw_dataset: LightweightInput,
    pag_dataset: LightweightInput,
    bmw_dataset: LightweightInput,
    volvo_dataset: LightweightInput,
    psa_dataset: LightweightInput,
    rsa_dataset: LightweightInput,
    ford_dataset: LightweightInput,
) -> None:
    result = pl.concat(
        [
            fca_dataset.polars(),
            jlr_dataset.polars(),
            fca_gsw_dataset.polars(),
            pag_dataset.polars(),
            bmw_dataset.polars(),
            volvo_dataset.polars(),
            psa_dataset.polars(),
            rsa_dataset.polars(),
            ford_dataset.polars(),
        ]
    ).cast(MasterTable.SCHEMA)
    output_dataset.write_table(result)
