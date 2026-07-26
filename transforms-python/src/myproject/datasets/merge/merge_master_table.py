import polars as pl
from ..shared import sanitize_nan
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.master_table import MasterTable
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.cda676e7-9cf1-4665-8a25-3a87cdff7982", checks=MasterTable.checks(),
    ),
    fca_dataset=Input("ri.foundry.main.dataset.1d37051a-6765-4d4a-b4d3-4b42d6d613a7", checks=MasterTable.checks(prefix=Customer.FCA)),
    jlr_dataset=Input("ri.foundry.main.dataset.de73a14b-6359-4d5d-95b7-47252b3e262d", checks=MasterTable.checks(prefix=Customer.JLR)),
    fca_gsw_dataset=Input("ri.foundry.main.dataset.13af73e3-fbc2-4511-ae70-ad988d3fe824", checks=MasterTable.checks(prefix=Customer.FCA + " GSW")),
    pag_dataset=Input("ri.foundry.main.dataset.fad7875b-958c-4228-9895-5a6b96c9d8cc", checks=MasterTable.checks(prefix=Customer.PAG)),
    bmw_dataset=Input("ri.foundry.main.dataset.7f979953-de22-4923-a54e-d0c27c8d72f3", checks=MasterTable.checks(prefix=Customer.BMW)),
    volvo_dataset=Input("ri.foundry.main.dataset.71f3033c-e10c-476c-8d9b-72dd05b66aa2", checks=MasterTable.checks(prefix=Customer.VOLVO)),
    psa_dataset=Input("ri.foundry.main.dataset.0d0beb66-afa0-4420-9ef4-1186bed98c2c", checks=MasterTable.checks(prefix=Customer.PSA)),
    rsa_dataset=Input("ri.foundry.main.dataset.390b543f-bf1a-4972-a55b-4683512a26e3", checks=MasterTable.checks(prefix=Customer.RSA)),
    ford_dataset=Input("ri.foundry.main.dataset.ce153cde-c670-4653-b6b4-ad55ff8653d1", checks=MasterTable.checks(prefix=Customer.FORD)),
    audi_fg_dataset=Input("ri.foundry.main.dataset.90db68b1-365f-4b30-af35-80c1ea4c290c", checks=MasterTable.checks(prefix=Customer.AUDI + " FG")),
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
    audi_fg_dataset: LightweightInput,
) -> None:
    frames = [
        fca_dataset.polars(),
        jlr_dataset.polars(),
        fca_gsw_dataset.polars(),
        pag_dataset.polars(),
        bmw_dataset.polars(),
        volvo_dataset.polars(),
        psa_dataset.polars(),
        rsa_dataset.polars(),
        ford_dataset.polars(),
        audi_fg_dataset.polars(),
    ]
    # Project every customer to the standardized schema before concatenation so
    # missing country fields fail at the responsible customer boundary.
    standardized = [df.select(MasterTable.SCHEMA.names()).cast(MasterTable.SCHEMA) for df in frames]
    result = pl.concat(standardized, how="vertical")
    output_dataset.write_table(sanitize_nan(result))
