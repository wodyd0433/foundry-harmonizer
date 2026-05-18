"""JLR Claim Extra Item — Merge Quarterly + Sample Market extra cost items (unpivot)."""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.customer import Customer
from ...schemas.claim_extra_item import ClaimExtraItem

# Quarterly extra cost columns
_QTR_EXTRA_COLS = [
    "Logistic",
    "Landing",
    "Handling",
    "Sundry",
    "Market_Specific_VAT",
    "Associate",
    "Mark_up",
]
# Sample Market extra cost columns
_SM_EXTRA_COLS = ["Handling", "Miscellaneous"]


def _build_extra_items(
    df: pl.LazyFrame,
    claim_id_col: str,
    vehicle_name_col: str,
    extra_cols: list[str],
) -> pl.DataFrame:
    """Unpivot extra cost columns into rows, filtering out zero-cost entries."""
    agg_exprs = [pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0).first().alias(c) for c in extra_cols]

    claim_extra = df.group_by(claim_id_col).agg(
        pl.first("VIN"),
        pl.first(vehicle_name_col).alias("_vehicle_name"),
        pl.first("technical_factor"),
        pl.first("Replacement_Type").alias("_replacement_type"),
        *agg_exprs,
    )

    frames = []
    for col_name in extra_cols:
        frame = claim_extra.select(
            pl.concat_str(
                [
                    pl.lit(Customer.JLR + "-"),
                    pl.col("VIN"),
                    pl.lit("-"),
                    pl.col(claim_id_col),
                    pl.lit(f"-extra-{col_name}"),
                ]
            ).alias(ClaimExtraItem.claim_extra_item_pk),
            pl.concat_str(
                [
                    pl.lit(Customer.JLR + "-"),
                    pl.col("VIN"),
                    pl.lit("-"),
                    pl.col(claim_id_col),
                ]
            ).alias(ClaimExtraItem.claim_pk),
            pl.col("VIN").alias(ClaimExtraItem.vin),
            pl.lit(Customer.JLR).alias(ClaimExtraItem.customer_id),
            pl.lit(col_name).alias(ClaimExtraItem.extra_code),
            pl.lit(col_name.replace("_", " ")).alias(ClaimExtraItem.extra_description),
            pl.col(col_name).alias(ClaimExtraItem.extra_cost),
            pl.lit("GBP").cast(pl.Utf8).alias(ClaimExtraItem.currency_code),
            pl.lit(1.30).cast(pl.Float64).alias(ClaimExtraItem.exchange_rate_to_usd),
            (pl.col(col_name) * pl.lit(1.30)).alias(ClaimExtraItem.extra_cost_usd),
            pl.lit(None).cast(pl.Date).alias(ClaimExtraItem.paid_date),
            (pl.col("technical_factor") / 100.0).alias(ClaimExtraItem.technical_factor),
            (pl.col(col_name) * (pl.col("technical_factor") / 100.0)).alias(ClaimExtraItem.extra_cost_tf),
            (pl.col(col_name) * pl.lit(1.30) * (pl.col("technical_factor") / 100.0)).alias(
                ClaimExtraItem.extra_cost_usd_tf
            ),
            pl.col("_vehicle_name").str.extract(r"\(([^)]+)\)", 1).alias(ClaimExtraItem.project),
            pl.col("_replacement_type").alias(ClaimExtraItem.component),
        ).filter(pl.col(ClaimExtraItem.extra_cost) != 0.0)
        frames.append(frame)

    return pl.concat([f.collect() for f in frames])


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.31f5192f-d641-4d48-a9c1-80a8de048148",
        checks=ClaimExtraItem.checks(),
    ),
    qtr_enriched=Input("ri.foundry.main.dataset.01a8ad36-b5e5-4722-a80e-79f5757efd96"),  # quarterly_enriched,
    sm_enriched=Input("ri.foundry.main.dataset.d9721cdb-6a31-424b-9eb7-f691f7b5464c"),  # samplemarket_enriched,
)
def compute(
    output_dataset: LightweightOutput,
    qtr_enriched: LightweightInput,
    sm_enriched: LightweightInput,
):
    # -----------------------------------------------------------
    # 1. Quarterly extra items (Claim_ID based)
    # -----------------------------------------------------------
    qtr_result = _build_extra_items(
        qtr_enriched.polars(lazy=True),
        "Claim_ID",
        "vehicle_name",
        _QTR_EXTRA_COLS,
    )

    # -----------------------------------------------------------
    # 2. Sample Market extra items (Wr_Label based)
    # -----------------------------------------------------------
    sm_result = _build_extra_items(
        sm_enriched.polars(lazy=True),
        "Wr_Label",
        "issue_vehicle_name",
        _SM_EXTRA_COLS,
    )

    # -----------------------------------------------------------
    # 3. Merge QTR + SM
    # -----------------------------------------------------------
    sm_collected = sm_enriched.polars()
    result = pl.concat([qtr_result, sm_result]) if not sm_collected.is_empty() else qtr_result
    output_dataset.write_table(result)
