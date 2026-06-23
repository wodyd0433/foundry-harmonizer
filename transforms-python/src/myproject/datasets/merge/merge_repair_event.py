import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.repair_event import RepairEvent


@transform.using(
    output_dataset=Output("ri.foundry.main.dataset.916bb95a-0658-4ec6-91c2-299b081e3f8c", checks=RepairEvent.checks()),
    fca_dataset=Input("ri.foundry.main.dataset.c8625903-0d5d-4905-8c9f-cda745887282"),
    ford_dataset=Input("ri.foundry.main.dataset.ca568ac5-f7c9-43f9-af3c-d66ff558ccf0"),
    jlr_dataset=Input("ri.foundry.main.dataset.b797cee7-b578-48cd-b947-dd758025e0e1"),
    fca_gsw_dataset=Input("ri.foundry.main.dataset.bed09724-1a75-4bbe-b8a4-74428d1d3cd4"),
    pag_dataset=Input("ri.foundry.main.dataset.1ba08e29-6127-4af3-a798-b1285ff4f13c"),
    bmw_dataset=Input("ri.foundry.main.dataset.08581315-eb82-4328-8243-77cbd869af18"),
    gm_dataset=Input("ri.foundry.main.dataset.e8e8f8aa-b68c-4194-b46d-bfd307f458fb"),
    hkmc_dataset=Input("ri.foundry.main.dataset.e3867dcf-e2fc-4e16-9d05-820d4ef6ce47"),
    psa_dataset=Input("ri.foundry.main.dataset.8f0666b9-ab7e-4cf1-8c27-c7db42a2acdf"),
    volvo_dataset=Input("ri.foundry.main.dataset.051a36d2-cfb4-4a3e-bc12-91a109054973"),
    rsa_dataset=Input("ri.foundry.main.dataset.4adde5fb-1270-48a2-825d-71f6ef7198aa"),
    vw_dataset=Input(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
        "Datasets/Customers/VW/02. Field Action_Specific/Harmonized/VW Repair Event"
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
    result = result.select(RepairEvent.SCHEMA.names()).cast(RepairEvent.SCHEMA)
    output_dataset.write_table(result)
