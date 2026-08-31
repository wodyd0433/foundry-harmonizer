import polars as pl
from ..shared import sanitize_nan
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.repair_event import RepairEvent
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.916bb95a-0658-4ec6-91c2-299b081e3f8c", checks=RepairEvent.checks(),
    ),
    fca_dataset=Input("ri.foundry.main.dataset.c8625903-0d5d-4905-8c9f-cda745887282", checks=RepairEvent.checks(prefix=Customer.FCA)),
    ford_dataset=Input("ri.foundry.main.dataset.ca568ac5-f7c9-43f9-af3c-d66ff558ccf0", checks=RepairEvent.checks(prefix=Customer.FORD)),
    jlr_dataset=Input("ri.foundry.main.dataset.b797cee7-b578-48cd-b947-dd758025e0e1", checks=RepairEvent.checks(prefix=Customer.JLR)),
    fca_gsw_dataset=Input("ri.foundry.main.dataset.bed09724-1a75-4bbe-b8a4-74428d1d3cd4", checks=RepairEvent.checks(prefix=Customer.FCA + " GSW")),
    pag_dataset=Input("ri.foundry.main.dataset.1ba08e29-6127-4af3-a798-b1285ff4f13c", checks=RepairEvent.checks(prefix=Customer.PAG)),
    bmw_dataset=Input("ri.foundry.main.dataset.deaedd33-c40d-4a6f-b3e8-59cc6b178a6b", checks=RepairEvent.checks(prefix=Customer.BMW)),
    gm_dataset=Input("ri.foundry.main.dataset.e8e8f8aa-b68c-4194-b46d-bfd307f458fb", checks=RepairEvent.checks(prefix=Customer.GM)),
    bolt_recall_vins=Input("ri.foundry.main.dataset.62de1503-b1c9-4603-9d10-1e868a73fa12"),
    hkmc_dataset=Input("ri.foundry.main.dataset.e3867dcf-e2fc-4e16-9d05-820d4ef6ce47", checks=RepairEvent.checks(prefix=Customer.HKMC)),
    psa_dataset=Input("ri.foundry.main.dataset.8f0666b9-ab7e-4cf1-8c27-c7db42a2acdf", checks=RepairEvent.checks(prefix=Customer.PSA)),
    volvo_dataset=Input("ri.foundry.main.dataset.051a36d2-cfb4-4a3e-bc12-91a109054973", checks=RepairEvent.checks(prefix=Customer.VOLVO)),
    rsa_dataset=Input("ri.foundry.main.dataset.4adde5fb-1270-48a2-825d-71f6ef7198aa", checks=RepairEvent.checks(prefix=Customer.RSA)),
    vw_dataset=Input("ri.foundry.main.dataset.b7268c89-9711-4eb7-bd16-7a90cdb48ac7", checks=RepairEvent.checks(prefix=Customer.VW)),
    vw_fg_dataset=Input("ri.foundry.main.dataset.385f4af6-0038-4be7-b7f5-506147f22893", checks=RepairEvent.checks(prefix=Customer.VW + " FG")),
    audi_fg_dataset=Input("ri.foundry.main.dataset.fce9e8ad-3d99-489c-ab1c-b637d9367936", checks=RepairEvent.checks(prefix=Customer.AUDI + " FG")),
    vw_fa_dataset=Input("ri.foundry.main.dataset.f7ba296c-e4f8-4ba5-91da-1743badf4857", checks=RepairEvent.checks(prefix=Customer.VW + " FA")),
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
    bolt_recall_vins: LightweightInput,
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
        ],
        how="diagonal",
    )
    result = result.select(RepairEvent.SCHEMA.names()).cast(RepairEvent.SCHEMA)

    # Enrich GM BOLT repair events with the N2.2 recall program category.
    # The source also contains N2.1 rows whose category is null; only the two
    # explicitly classified N2.2 populations are user-facing in ClaimGuard.
    recall_lookup = (
        bolt_recall_vins.polars(lazy=True)
        .filter(pl.col("category").is_in(["팩교체리콜", "진단SW리콜"]))
        .select(
            pl.col("vin")
            .cast(pl.String)
            .str.strip_chars()
            .str.to_uppercase()
            .alias("_recall_vin"),
            pl.col("category").cast(pl.String).alias("_matched_recall_category"),
        )
        .unique(subset=["_recall_vin"])
        .collect()
    )
    result = (
        result.with_columns(
            pl.col("vin")
            .cast(pl.String)
            .str.strip_chars()
            .str.to_uppercase()
            .alias("_recall_vin")
        )
        .join(recall_lookup, on="_recall_vin", how="left")
        .with_columns(
            pl.when(
                (pl.col("customer_id") == "GM")
                & (pl.col("project") == "BOLT")
            )
            .then(pl.col("_matched_recall_category"))
            .otherwise(pl.lit(None, dtype=pl.String))
            .alias("recall_category")
        )
        .drop("_recall_vin", "_matched_recall_category")
    )
    output_dataset.write_table(sanitize_nan(result))
