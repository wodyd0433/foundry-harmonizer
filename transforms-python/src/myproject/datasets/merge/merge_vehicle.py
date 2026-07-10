import polars as pl
from ..shared import sanitize_nan
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.vehicle import Vehicle
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.60126a64-6925-4fd5-a9c5-17d8978054d0", checks=Vehicle.checks(),
    ),
    fca_dataset=Input("ri.foundry.main.dataset.71a51075-82a3-45e4-a807-c29ad7fec372", checks=Vehicle.checks(prefix=Customer.FCA)),
    ford_dataset=Input("ri.foundry.main.dataset.54133739-513e-4f37-9743-c532d5c79a8e", checks=Vehicle.checks(prefix=Customer.FORD)),
    jlr_dataset=Input("ri.foundry.main.dataset.40d15429-5985-4fe4-8c56-37b3825b8bb6", checks=Vehicle.checks(prefix=Customer.JLR)),
    fca_gsw_dataset=Input("ri.foundry.main.dataset.9dafd95a-0b19-488d-870a-4759c197a3cb", checks=Vehicle.checks(prefix=Customer.FCA + " GSW")),
    pag_dataset=Input("ri.foundry.main.dataset.1e2cd922-5b0e-4f50-b866-3d5a628313f4", checks=Vehicle.checks(prefix=Customer.PAG)),
    bmw_dataset=Input("ri.foundry.main.dataset.df0586d1-0561-4b8c-bef1-eafa738d7482", checks=Vehicle.checks(prefix=Customer.BMW)),
    gm_dataset=Input("ri.foundry.main.dataset.97c3882e-59b4-43ef-b126-f242a87a458e", checks=Vehicle.checks(prefix=Customer.GM)),
    hkmc_dataset=Input("ri.foundry.main.dataset.caa36dcb-5905-4cfd-90a8-12d73c92ad3c", checks=Vehicle.checks(prefix=Customer.HKMC)),
    psa_dataset=Input("ri.foundry.main.dataset.c089cf80-eb2b-4dd3-8734-eaf1d7f1ec6c", checks=Vehicle.checks(prefix=Customer.PSA)),
    volvo_dataset=Input("ri.foundry.main.dataset.d3b50947-7724-4963-b83e-c92d0abefaa1", checks=Vehicle.checks(prefix=Customer.VOLVO)),
    rsa_dataset=Input("ri.foundry.main.dataset.aa9d34d4-a1e7-4ea1-939c-f72caf69921f", checks=Vehicle.checks(prefix=Customer.RSA)),
    vw_dataset=Input("ri.foundry.main.dataset.ba63b82a-9e7c-45ab-81f4-0106d8f36356", checks=Vehicle.checks(prefix=Customer.VW)),
    vw_fg_dataset=Input("ri.foundry.main.dataset.fcfa0c0b-4d51-4342-bac4-5efed923c25f", checks=Vehicle.checks(prefix=Customer.VW + " FG")),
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
        ],
        how="diagonal",
    )
    result = result.select(Vehicle.SCHEMA.names()).cast(Vehicle.SCHEMA)
    output_dataset.write_table(sanitize_nan(result))
