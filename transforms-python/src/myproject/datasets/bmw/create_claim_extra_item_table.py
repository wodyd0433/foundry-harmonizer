"""BMW Claim Extra Item — Handling_Charge, Surcharge, Additional_parts_total, Other_costs as extra cost items.

BMW invoice extra cost columns vary per row (not necessarily repeated):
  - Handling_Charge: dealer handling charge
  - Surcharge (Surcharge_for_purchasing_costs): purchasing surcharge
  - Additional_parts_total : 5% of part costs
  - Other_costs: other miscellaneous costs

One extra item row is generated per (row, extra_type), including zero-cost rows.
We process row-by-row (no group_by) and use a sequential index for PK uniqueness.
technical_factor = 0.50 (stored as fraction in enriched, not percentage).

Note: All rows are included (no filter on extra_cost > 0) to preserve stable
sequential indices across downstream pipeline stages.
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.claim_extra_item import ClaimExtraItem

# BMW extra cost columns (already float in enriched, except Other_costs which is STRING)
_BMW_EXTRA_COLS = ["Handling_Charge", "Surcharge", "Additional_parts_total", "Other_costs"]


def _build_extra_items(
    df: pl.LazyFrame,
    extra_cols: list[str],
) -> pl.DataFrame:
    """Unpivot extra cost columns into rows, filtering out zero/null entries."""
    # Other_costs is STRING in enriched data, so cast to Float64
    cast_exprs = [pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0).alias(c) for c in extra_cols]

    base = df.with_columns(*cast_exprs).with_columns(
        pl.cum_count("Claim_ID").over("VIN", "Claim_ID", "Part_basket").alias("_group_idx"),
    )

    frames = []
    for col_name in extra_cols:
        frame = base.select(
            pl.concat_str(
                [
                    pl.lit("BMW-"),
                    pl.col("VIN"),
                    pl.lit("-"),
                    pl.col("Claim_ID"),
                    pl.lit(f"-extra-{col_name}"),
                    pl.lit("-"),
                    pl.col("Part_basket").fill_null("unknown"),
                    pl.lit("-"),
                    pl.col("_group_idx").cast(pl.Utf8),
                ]
            ).alias(ClaimExtraItem.claim_extra_item_pk),
            pl.concat_str(
                [
                    pl.lit("BMW-"),
                    pl.col("VIN"),
                    pl.lit("-"),
                    pl.col("Claim_ID"),
                ]
            ).alias(ClaimExtraItem.claim_pk),
            pl.col("VIN").alias(ClaimExtraItem.vin),
            pl.lit(Customer.BMW).alias(ClaimExtraItem.customer_id),
            pl.lit(col_name).alias(ClaimExtraItem.extra_code),
            pl.lit(col_name.replace("_", " ")).alias(ClaimExtraItem.extra_description),
            pl.col(col_name).alias(ClaimExtraItem.extra_cost),
            pl.col("currency_code").alias(ClaimExtraItem.currency_code),
            pl.col("exchange_rate_to_usd").alias(ClaimExtraItem.exchange_rate_to_usd),
            (pl.col(col_name) * pl.col("exchange_rate_to_usd")).alias(ClaimExtraItem.extra_cost_usd),
            pl.col("Credit_note_date").alias(ClaimExtraItem.paid_date),
            pl.col("technical_factor").alias(ClaimExtraItem.technical_factor),
            (pl.col(col_name) * pl.col("technical_factor")).alias(ClaimExtraItem.extra_cost_tf),
            (pl.col(col_name) * pl.col("exchange_rate_to_usd") * pl.col("technical_factor")).alias(
                ClaimExtraItem.extra_cost_usd_tf
            ),
            pl.col("Project").alias(ClaimExtraItem.project),
            pl.lit("Pack").alias(ClaimExtraItem.component),
        )
        frames.append(frame.collect())

    return pl.concat(frames) if frames else pl.DataFrame(schema=ClaimExtraItem.SCHEMA)


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.6e7cc1c5-2c8e-4fcd-8a23-a4a427ffc021",
        checks=ClaimExtraItem.checks(),
    ),
    bmw_enriched=Input("ri.foundry.main.dataset.81115616-22ad-45f5-8df9-a1ff06f8f330"),
)
def compute_1(output_dataset: LightweightOutput, bmw_enriched: LightweightInput):
    result = _build_extra_items(
        bmw_enriched.polars(lazy=True),
        _BMW_EXTRA_COLS,
    )
    output_dataset.write_table(result)


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.11d89b20-3448-427f-8f8a-46e87ebd7cec",
        checks=ClaimExtraItem.checks(),
    ),
    bmw_enriched=Input("ri.foundry.main.dataset.6994bf0f-3d35-4ecf-9900-42c257e49a01"),
)
def compute_2(output_dataset: LightweightOutput, bmw_enriched: LightweightInput):
    result = _build_extra_items(
        bmw_enriched.polars(lazy=True),
        _BMW_EXTRA_COLS,
    )
    output_dataset.write_table(result)
