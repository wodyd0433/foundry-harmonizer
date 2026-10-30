"""VW FA Claim Labor Item — deployed rows/keys plus additive APOS metadata.

The pre-existing item grain, row filter, primary-key sequence, literal labor metadata,
hours, costs, project, component, and negotiated effective TF semantics are preserved
exactly.  Downloader APOS values are appended under ``source_*`` names so validation
can inspect them without changing the stable ontology-facing item contract.
"""
import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ....schemas.claim_labor_item import ClaimLaborItem
from . import _constants as C

CAMPAIGN_CODE = "campaign_code"
SOURCE_LABOR_CODE = "source_labor_code"
SOURCE_LABOR_DESCRIPTION = "source_labor_description"


def build_labor_items(
    vw_harmonized: pl.LazyFrame,
    module_pn_master: pl.LazyFrame,
    negotiated_tf_master: pl.LazyFrame,
) -> pl.LazyFrame:
    """Build deployed-compatible labor items and append source APOS metadata.

    In particular, this intentionally uses ``C.add_pk_columns`` and
    ``C.line_seq_pk_expr`` exactly as the deployed transform does.  It also keeps every
    row with a VIN and repair date, including part-only and zero-labor rows.  The source
    labor fields are copied only as additive payload and never participate in filtering,
    ordering, keying, or any pre-existing field calculation.
    """
    fx = pl.lit(C.DEFAULT_EXCHANGE_RATE_TO_USD)
    source_labor_code = pl.col("labor_code").cast(pl.Utf8, strict=False)
    has_source_labor = source_labor_code.is_not_null() & (
        source_labor_code.str.strip_chars() != ""
    )
    enriched = (
        C.apply_project_mapping(
            C.add_pk_columns(vw_harmonized),
            module_pn_master,
        )
        .filter(pl.col("vin").is_not_null() & pl.col("repair_date").is_not_null())
        .with_columns(
            C.claim_pk_expr().alias("_claim_pk"),
            C.line_seq_pk_expr().alias("_line_pk"),
            (pl.col("tf").cast(pl.Float64).abs() / 100.0).alias("_tf_decimal"),
            pl.col("project").alias("_project"),
            pl.when(pl.col("labor_hour") > 0)
            .then(pl.col("labor_cost_tf100") / pl.col("labor_hour"))
            .otherwise(None)
            .alias("_cost_per_hour"),
        )
    )
    return C.add_negotiated_effective_tf(enriched, negotiated_tf_master).select(
        (pl.col("_line_pk") + pl.lit("-LABOR")).alias(
            ClaimLaborItem.claim_labor_item_pk
        ),
        pl.col("_claim_pk").alias(ClaimLaborItem.claim_pk),
        pl.col("vin").alias(ClaimLaborItem.vin),
        pl.col("customer_id").alias(ClaimLaborItem.customer_id),
        pl.lit(C.LABOR_CODE).alias(ClaimLaborItem.labor_code),
        pl.lit(None, dtype=pl.Utf8).alias(ClaimLaborItem.labor_description),
        pl.col("labor_hour").alias(ClaimLaborItem.labor_hours),
        pl.col("labor_cost_tf100").alias(ClaimLaborItem.labor_cost),
        pl.col("_cost_per_hour").alias(ClaimLaborItem.cost_per_hour),
        pl.lit(C.DEFAULT_CURRENCY).alias(ClaimLaborItem.currency_code),
        fx.alias(ClaimLaborItem.exchange_rate_to_usd),
        (pl.col("labor_cost_tf100") * fx).alias(ClaimLaborItem.labor_cost_usd),
        pl.lit(None, dtype=pl.Date).alias(ClaimLaborItem.paid_date),
        pl.col("_effective_tf").alias(ClaimLaborItem.technical_factor),
        (pl.col("labor_cost_tf100") * pl.col("_effective_tf")).alias(
            ClaimLaborItem.labor_cost_tf
        ),
        (pl.col("labor_cost_tf100") * pl.col("_effective_tf") * fx).alias(
            ClaimLaborItem.labor_cost_usd_tf
        ),
        pl.col("_project").alias(ClaimLaborItem.project),
        pl.lit(C.COMPONENT).alias(ClaimLaborItem.component),
        pl.col(CAMPAIGN_CODE).alias(CAMPAIGN_CODE),
        pl.when(has_source_labor)
        .then(pl.col("labor_code"))
        .otherwise(pl.lit(None, dtype=pl.Utf8))
        .alias(SOURCE_LABOR_CODE),
        pl.when(has_source_labor)
        .then(pl.col("labor_description"))
        .otherwise(pl.lit(None, dtype=pl.Utf8))
        .alias(SOURCE_LABOR_DESCRIPTION),
    )


@transform.using(
    output_dataset=Output("ri.foundry.main.dataset.b6fb7603-6b49-463d-b153-6627a803b934", checks=ClaimLaborItem.checks()),
    vw_harmonized=Input("ri.foundry.main.dataset.0f8ade2a-344f-4c7d-bea2-90146830148d"),
    module_pn_master=Input("ri.foundry.main.dataset.73164a57-a637-44e7-ba0c-8f1b7d63fad5"),
    negotiated_tf_master=Input("ri.foundry.main.dataset.90efb738-4dea-4b69-bdd5-ea1bf26d7bbf"),
)
def compute(
    output_dataset: LightweightOutput,
    vw_harmonized: LightweightInput,
    module_pn_master: LightweightInput,
    negotiated_tf_master: LightweightInput,
) -> None:
    # Keep the deployed eager materialization boundary as part of compatibility.
    result = build_labor_items(
        vw_harmonized.polars(lazy=True),
        module_pn_master.polars(lazy=True),
        negotiated_tf_master.polars(lazy=True),
    ).collect()
    output_dataset.write_table(result)
