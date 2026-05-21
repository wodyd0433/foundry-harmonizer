import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.warranty_claim import WarrantyClaim


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.2a81761b-38d7-4f71-9a7c-c2a778bc8d9d", checks=WarrantyClaim.checks()
    ),
    fca_dataset=Input("ri.foundry.main.dataset.5b89166e-09c8-469f-b507-2bcb59962c9e"),
    ford_dataset=Input("ri.foundry.main.dataset.3e261f0c-354d-471f-82be-129b4cb454d4"),
    jlr_dataset=Input("ri.foundry.main.dataset.b6938b84-01bb-4e32-a575-94cae12f777e"),
    fca_gsw_dataset=Input("ri.foundry.main.dataset.f8e3d108-d407-4ca3-8fc5-74807d552c04"),
    pag_dataset=Input("ri.foundry.main.dataset.7292073b-61db-47c8-bdac-41c2e9af1ece"),
    bmw_dataset=Input("ri.foundry.main.dataset.29a93272-5489-4503-979e-8aaa045849b5"),
    gm_bolt_dataset=Input("ri.foundry.main.dataset.ad5c5cd9-61c3-449e-bc1b-a45a67bdecf5"),
    gm_vitm_dataset=Input("ri.foundry.main.dataset.8fad465e-315e-4418-b64c-73158dabe896"),
    hkmc_dataset=Input("ri.foundry.main.dataset.99a4936b-9c88-4a72-9b95-9b55a36303b9"),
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
        how="diagonal",  # 고객별 추가 컬럼(e.g. JLR invoice_filename) 허용
    )
    result = result.cast(WarrantyClaim.SCHEMA).select(WarrantyClaim.SCHEMA.names())  # 표준 스키마 컬럼만 최종 출력
    output_dataset.write_table(result)
