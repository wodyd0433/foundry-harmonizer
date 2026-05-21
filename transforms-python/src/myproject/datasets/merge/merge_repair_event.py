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
    bmw_dataset=Input("ri.foundry.main.dataset.490eb375-3f89-41ae-9ece-21e32f6e8b85"),
    gm_bolt_dataset=Input("ri.foundry.main.dataset.8788bce2-1f4d-400a-8d4d-079955733a04"),
    gm_vitm_dataset=Input("ri.foundry.main.dataset.b0eaf954-566e-4950-8e82-8fed18ef03ae"),
    hkmc_dataset=Input("ri.foundry.main.dataset.e3867dcf-e2fc-4e16-9d05-820d4ef6ce47"),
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
        how="diagonal",
    )
    result = result.select(RepairEvent.SCHEMA.names()).cast(RepairEvent.SCHEMA)
    output_dataset.write_table(result)
