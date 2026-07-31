"""Merge all customer-specific Invoice-Project Links into a single dataset.

Pattern follows merge_invoice_claim_link.py.
"""

import polars as pl
from ..shared import sanitize_nan
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.invoice import InvoiceProjectLink
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.a5c222c9-89ad-4d52-9c65-dcfb9121e2f5",
        checks=InvoiceProjectLink.checks(),
    ),
    fca_link=Input("ri.foundry.main.dataset.6841a012-b84c-433b-88e5-13f95070e39a", checks=InvoiceProjectLink.checks(prefix=Customer.FCA)),
    fca_gsw_link=Input("ri.foundry.main.dataset.c2b2c8f9-2c09-4bcd-905b-16efcd648d77", checks=InvoiceProjectLink.checks(prefix=Customer.FCA + " GSW")),
    ford_link=Input("ri.foundry.main.dataset.c855c34d-fc12-48f3-86f1-0534b75675c0", checks=InvoiceProjectLink.checks(prefix=Customer.FORD)),
    gm_link=Input("ri.foundry.main.dataset.5a8d8ba4-4cf6-4c32-b068-6fd7c2b2df65", checks=InvoiceProjectLink.checks(prefix=Customer.GM)),
    hkmc_link=Input("ri.foundry.main.dataset.ccd03b34-a0ed-4a48-a309-28ea51ede1d8", checks=InvoiceProjectLink.checks(prefix=Customer.HKMC)),
    jlr_link=Input("ri.foundry.main.dataset.46778757-fe36-4bc1-8889-0993cd77f2e0", checks=InvoiceProjectLink.checks(prefix=Customer.JLR)),
    pag_link=Input("ri.foundry.main.dataset.286f3c7c-2373-4885-b38d-0b9745b0909e", checks=InvoiceProjectLink.checks(prefix=Customer.PAG)),
    psa_link=Input("ri.foundry.main.dataset.dd3b239e-fa1f-4555-b0f4-0a7a79fccf48", checks=InvoiceProjectLink.checks(prefix=Customer.PSA)),
    rsa_link=Input("ri.foundry.main.dataset.51cf875a-0494-4350-81af-972a6648e824", checks=InvoiceProjectLink.checks(prefix=Customer.RSA)),
    vw_link=Input("ri.foundry.main.dataset.3559c7f8-9a2e-4015-b05e-2d7fa4c8d2b7", checks=InvoiceProjectLink.checks(prefix=Customer.VW)),
    vw_fg_link=Input("ri.foundry.main.dataset.d0a6d3ed-407d-4b24-a572-27bb2eca0e2f", checks=InvoiceProjectLink.checks(prefix=Customer.VW + " FG")),
    bmw_link=Input("ri.foundry.main.dataset.1d75e526-ab62-4c3e-937f-ae2a2f8a20dc", checks=InvoiceProjectLink.checks(prefix=Customer.BMW)),
    bmw_nocap_link=Input("ri.foundry.main.dataset.03b99434-0ab9-43e1-8401-45f151cb8146", checks=InvoiceProjectLink.checks(prefix=Customer.BMW + " NoCap")),
    volvo_link=Input("ri.foundry.main.dataset.c822b89c-3c24-406c-9afe-6b4d073c53b3", checks=InvoiceProjectLink.checks(prefix=Customer.VOLVO)),
    audi_fg_link=Input("ri.foundry.main.dataset.d97eabc1-7636-4120-b949-c3c4aa202c53", checks=InvoiceProjectLink.checks(prefix=Customer.AUDI + " FG")),
    vw_fa_link=Input("ri.foundry.main.dataset.752147c9-b988-4569-8aab-03b0f9f37de4", checks=InvoiceProjectLink.checks(prefix=Customer.VW + " FA")),
)
def compute(
    output_dataset: LightweightOutput,
    fca_link: LightweightInput,
    fca_gsw_link: LightweightInput,
    ford_link: LightweightInput,
    gm_link: LightweightInput,
    hkmc_link: LightweightInput,
    jlr_link: LightweightInput,
    pag_link: LightweightInput,
    psa_link: LightweightInput,
    rsa_link: LightweightInput,
    vw_link: LightweightInput,
    vw_fg_link: LightweightInput,
    bmw_link: LightweightInput,
    bmw_nocap_link: LightweightInput,
    volvo_link: LightweightInput,
    audi_fg_link: LightweightInput,
    vw_fa_link: LightweightInput,
) -> None:
    result = pl.concat(
        [
            fca_link.polars(),
            fca_gsw_link.polars(),
            ford_link.polars(),
            gm_link.polars(),
            hkmc_link.polars(),
            jlr_link.polars(),
            pag_link.polars(),
            psa_link.polars(),
            rsa_link.polars(),
            vw_link.polars(),
            vw_fg_link.polars(),
            bmw_link.polars(),
            bmw_nocap_link.polars(),
            volvo_link.polars(),
            audi_fg_link.polars(),
            vw_fa_link.polars(),
        ],
        how="diagonal",
    )
    result = result.select(InvoiceProjectLink.SCHEMA.names()).cast(InvoiceProjectLink.SCHEMA)
    result = result.unique()
    output_dataset.write_table(sanitize_nan(result))
