import polars as pl
from ..shared import sanitize_nan
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.invoice import InvoiceClaimLink
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.1c85ab39-8b01-43b5-9f29-6c52eb2e645e", checks=InvoiceClaimLink.checks(),
    ),
    fca_link=Input("ri.foundry.main.dataset.308582c6-45da-4c87-b568-a67c5dc3ad9a", checks=InvoiceClaimLink.checks(prefix=Customer.FCA)),
    ford_link=Input("ri.foundry.main.dataset.3f1d225d-2c42-498a-8a03-a7ef9e5d9e40", checks=InvoiceClaimLink.checks(prefix=Customer.FORD)),
    jlr_link=Input("ri.foundry.main.dataset.afb24dbd-1d66-4c00-9f67-3e6b2746feb5", checks=InvoiceClaimLink.checks(prefix=Customer.JLR)),
    fca_gsw_link=Input("ri.foundry.main.dataset.f9af021d-7cc2-4923-8afa-63b97055cb50", checks=InvoiceClaimLink.checks(prefix=Customer.FCA + " GSW")),
    pag_link=Input("ri.foundry.main.dataset.5cc0b370-e4c2-42c9-a8dd-9fcf5741e162", checks=InvoiceClaimLink.checks(prefix=Customer.PAG)),
    bmw_link=Input("ri.foundry.main.dataset.6be6b39d-5d5b-4b87-9d41-793e01ad0938", checks=InvoiceClaimLink.checks(prefix=Customer.BMW)),
    gm_link=Input("ri.foundry.main.dataset.7e235351-7fbb-45f8-9d50-c609191b4369", checks=InvoiceClaimLink.checks(prefix=Customer.GM)),
    hkmc_link=Input("ri.foundry.main.dataset.8a96e4c8-d691-472b-b201-86f7ebe53734", checks=InvoiceClaimLink.checks(prefix=Customer.HKMC)),
    psa_link=Input("ri.foundry.main.dataset.0d6dd84c-d53b-4168-843c-5c2557188698", checks=InvoiceClaimLink.checks(prefix=Customer.PSA)),
    volvo_link=Input("ri.foundry.main.dataset.6cc2d933-aee3-4d3d-87a3-8a792e4f9fd6", checks=InvoiceClaimLink.checks(prefix=Customer.VOLVO)),
    rsa_link=Input("ri.foundry.main.dataset.2ae5e93d-7411-4798-ad56-6495b09912e7", checks=InvoiceClaimLink.checks(prefix=Customer.RSA)),
    vw_link=Input(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
        "Datasets/Customers/VW/02. Field Action_Specific/Harmonized/VW Invoice Claim Link"
    ),
    vw_fg_link=Input("ri.foundry.main.dataset.307e8533-ffd0-4406-b380-e78b948d188b", checks=InvoiceClaimLink.checks(prefix=Customer.VW + " FG")),
    audi_fg_link=Input("ri.foundry.main.dataset.b62b56e2-39fc-43dd-a548-7ce9341332ee", checks=InvoiceClaimLink.checks(prefix=Customer.AUDI + " FG")),
    vw_fa_link=Input("ri.foundry.main.dataset.8968d302-6a38-4770-bfce-c987c7371b88", checks=InvoiceClaimLink.checks(prefix=Customer.VW + " FA")),
)
def compute(
    output_dataset: LightweightOutput,
    fca_link: LightweightInput,
    ford_link: LightweightInput,
    jlr_link: LightweightInput,
    fca_gsw_link: LightweightInput,
    pag_link: LightweightInput,
    bmw_link: LightweightInput,
    gm_link: LightweightInput,
    hkmc_link: LightweightInput,
    psa_link: LightweightInput,
    volvo_link: LightweightInput,
    rsa_link: LightweightInput,
    vw_link: LightweightInput,
    vw_fg_link: LightweightInput,
    audi_fg_link: LightweightInput,
    vw_fa_link: LightweightInput,
) -> None:
    result = pl.concat(
        [
            fca_link.polars(),
            ford_link.polars(),
            jlr_link.polars(),
            fca_gsw_link.polars(),
            pag_link.polars(),
            bmw_link.polars(),
            gm_link.polars(),
            hkmc_link.polars(),
            psa_link.polars(),
            volvo_link.polars(),
            rsa_link.polars(),
            vw_link.polars(),
            vw_fg_link.polars(),
            audi_fg_link.polars(),
            vw_fa_link.polars(),
        ],
        how="diagonal",
    )
    result = result.select(InvoiceClaimLink.SCHEMA.names()).cast(InvoiceClaimLink.SCHEMA)
    output_dataset.write_table(sanitize_nan(result))
