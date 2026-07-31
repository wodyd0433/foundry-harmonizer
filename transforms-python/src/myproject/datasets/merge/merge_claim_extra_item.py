import polars as pl
from ..shared import sanitize_nan
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.claim_extra_item import ClaimExtraItem
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.c1700814-b1ca-4d2e-a151-cf2f64a207b9", checks=ClaimExtraItem.checks(),
    ),
    fca_dataset=Input("ri.foundry.main.dataset.4753359a-b1d9-43c8-8962-319303e0ac5b", checks=ClaimExtraItem.checks(prefix=Customer.FCA)),
    jlr_dataset=Input("ri.foundry.main.dataset.31f5192f-d641-4d48-a9c1-80a8de048148", checks=ClaimExtraItem.checks(prefix=Customer.JLR)),
    fca_gsw_dataset=Input("ri.foundry.main.dataset.761943cd-ff81-460d-bbad-42e9aaac244b", checks=ClaimExtraItem.checks(prefix=Customer.FCA + " GSW")),
    pag_dataset=Input("ri.foundry.main.dataset.3dc458c2-a999-4d24-a9f1-d8193a88253c", checks=ClaimExtraItem.checks(prefix=Customer.PAG)),
    bmw_dataset=Input("ri.foundry.main.dataset.11d89b20-3448-427f-8f8a-46e87ebd7cec", checks=ClaimExtraItem.checks(prefix=Customer.BMW)),
    gm_dataset=Input("ri.foundry.main.dataset.a7a7914c-7dd2-4c39-b379-a84e00888a76", checks=ClaimExtraItem.checks(prefix=Customer.GM)),
    hkmc_dataset=Input("ri.foundry.main.dataset.f0e98bb6-c496-4d00-b0c0-a1daac8d55df", checks=ClaimExtraItem.checks(prefix=Customer.HKMC)),
    psa_dataset=Input("ri.foundry.main.dataset.1d43854e-8723-4b9c-aa54-9ece12b5ff96", checks=ClaimExtraItem.checks(prefix=Customer.PSA)),
    volvo_dataset=Input("ri.foundry.main.dataset.39d6e458-b070-4c9e-8ad9-c79bdcf640d3", checks=ClaimExtraItem.checks(prefix=Customer.VOLVO)),
    rsa_dataset=Input("ri.foundry.main.dataset.ceddf59a-ba03-425c-82d2-9a310ce00e8a", checks=ClaimExtraItem.checks(prefix=Customer.RSA)),
    vw_dataset=Input("ri.foundry.main.dataset.17105342-9371-4f37-b632-92ac572e4e2d", checks=ClaimExtraItem.checks(prefix=Customer.VW)),
    vw_fg_dataset=Input("ri.foundry.main.dataset.3abf4e37-ae53-4f1e-b1c9-31bc60604586", checks=ClaimExtraItem.checks(prefix=Customer.VW + " FG")),
    audi_fg_dataset=Input("ri.foundry.main.dataset.bfbc6d6e-401c-42ef-94d1-4f4453e6b150", checks=ClaimExtraItem.checks(prefix=Customer.AUDI + " FG")),
    vw_fa_dataset=Input("ri.foundry.main.dataset.e5984412-96c3-4646-ae40-d7af894e3d1d", checks=ClaimExtraItem.checks(prefix=Customer.VW + " FA")),
)
def compute(
    output_dataset: LightweightOutput,
    fca_dataset: LightweightInput,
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
    result = result.select(ClaimExtraItem.SCHEMA.names()).cast(ClaimExtraItem.SCHEMA)
    output_dataset.write_table(sanitize_nan(result))
