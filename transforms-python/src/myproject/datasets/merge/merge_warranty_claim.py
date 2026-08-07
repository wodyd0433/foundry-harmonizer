import polars as pl
from ..shared import sanitize_nan, sanitize_mileage_type
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.warranty_claim import WarrantyClaim
from ...schemas.customer import Customer


def _standardize_warranty_frame(df: pl.DataFrame) -> pl.DataFrame:
    if WarrantyClaim.voc_code not in df.columns:
        df = df.with_columns(
            pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.voc_code)
        )
    return df.select(WarrantyClaim.VOLVO_SCHEMA.names()).cast(
        WarrantyClaim.VOLVO_SCHEMA
    )


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.2a81761b-38d7-4f71-9a7c-c2a778bc8d9d",
        checks=WarrantyClaim.checks(
            enforce_canonical_values=True,
            schema=WarrantyClaim.VOLVO_SCHEMA,
        ),
    ),
    fca_dataset=Input("ri.foundry.main.dataset.5b89166e-09c8-469f-b507-2bcb59962c9e", checks=WarrantyClaim.checks(prefix=Customer.FCA)),
    ford_dataset=Input("ri.foundry.main.dataset.3e261f0c-354d-471f-82be-129b4cb454d4", checks=WarrantyClaim.checks(prefix=Customer.FORD)),
    jlr_dataset=Input("ri.foundry.main.dataset.b6938b84-01bb-4e32-a575-94cae12f777e", checks=WarrantyClaim.checks(prefix=Customer.JLR)),
    fca_gsw_dataset=Input("ri.foundry.main.dataset.f8e3d108-d407-4ca3-8fc5-74807d552c04", checks=WarrantyClaim.checks(prefix=Customer.FCA + " GSW")),
    pag_dataset=Input("ri.foundry.main.dataset.7292073b-61db-47c8-bdac-41c2e9af1ece", checks=WarrantyClaim.checks(prefix=Customer.PAG)),
    bmw_dataset=Input("ri.foundry.main.dataset.eb3e81c7-1606-44b0-bff4-bd2a848e9032", checks=WarrantyClaim.checks(prefix=Customer.BMW)),
    gm_dataset=Input("ri.foundry.main.dataset.8233b34d-27d7-41f1-8641-12ddd8961b9d", checks=WarrantyClaim.checks(prefix=Customer.GM)),
    hkmc_dataset=Input("ri.foundry.main.dataset.99a4936b-9c88-4a72-9b95-9b55a36303b9", checks=WarrantyClaim.checks(prefix=Customer.HKMC)),
    psa_dataset=Input("ri.foundry.main.dataset.f32582a0-5dbd-4ea4-b3c3-7ff9c1481726", checks=WarrantyClaim.checks(prefix=Customer.PSA)),
    volvo_dataset=Input("ri.foundry.main.dataset.083dea00-52a5-42a4-81b3-090dca391efd", checks=WarrantyClaim.checks(prefix=Customer.VOLVO)),
    rsa_dataset=Input("ri.foundry.main.dataset.98f41c8e-ae6c-4eb9-a666-141990f13501", checks=WarrantyClaim.checks(prefix=Customer.RSA)),
    vw_dataset=Input("ri.foundry.main.dataset.2627055c-0676-423d-bfa3-c519573dfbea", checks=WarrantyClaim.checks(prefix=Customer.VW)),
    vw_fg_dataset=Input("ri.foundry.main.dataset.47a97a8c-b772-4b22-ab84-3bde575e3b80", checks=WarrantyClaim.checks(prefix=Customer.VW + " FG")),
    audi_fg_dataset=Input("ri.foundry.main.dataset.c84c6c14-a283-4d6d-84cf-c03610793018", checks=WarrantyClaim.checks(prefix=Customer.AUDI + " FG")),
    vw_fa_dataset=Input("ri.foundry.main.dataset.f5428f01-b19c-4b62-931a-453f75cb4658", checks=WarrantyClaim.checks(prefix=Customer.VW + " FA")),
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
    audi_fg_dataset: LightweightInput,
    vw_fa_dataset: LightweightInput,
) -> None:
    frames = [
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
        audi_fg_dataset.polars(),
        vw_fa_dataset.polars(),
    ]
    # Project each customer first so a missing standardized field fails locally.
    standardized = [_standardize_warranty_frame(df) for df in frames]
    result = pl.concat(standardized, how="vertical")
    result = sanitize_mileage_type(result)
    output_dataset.write_table(sanitize_nan(result))
