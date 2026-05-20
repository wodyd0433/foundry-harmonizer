"""BMW Claim Extra Item — Handling_Charge and Surcharge as extra cost items.

BMW invoice extra cost columns (claim-level, repeated on every part line):
  - Handling_Charge: dealer handling charge
  - Surcharge (Surcharge_for_purchasing_costs): purchasing surcharge

One extra item row is generated per (Claim_ID, extra_type) where cost > 0.
technical_factor = 0.50 (stored as fraction in enriched, not percentage).
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.claim_extra_item import ClaimExtraItem

# BMW extra cost columns (already float in enriched)
_BMW_EXTRA_COLS = ["Handling_Charge", "Surcharge"]


def _build_extra_items(
    df: pl.LazyFrame,
    extra_cols: list[str],
) -> pl.DataFrame:
    """Unpivot extra cost columns into rows, filtering out zero/null entries."""
    # Aggregate claim-level extra costs (take first since they repeat per line)
    agg_exprs = [pl.first(c).fill_null(0.0).alias(c) for c in extra_cols]

    claim_extra = df.group_by("Claim_ID").agg(
        pl.first("VIN"),
        pl.first("Credit_note_date"),
        pl.first("currency_code"),
        pl.first("technical_factor"),
        pl.first("exchange_rate_to_usd"),
        pl.first("Project"),
        *agg_exprs,
    )

    frames = []
    for col_name in extra_cols:
        frame = claim_extra.select(
            pl.concat_str(
                [
                    pl.lit("BMW-"),
                    pl.col("VIN"),
                    pl.lit("-"),
                    pl.col("Claim_ID"),
                    pl.lit(f"-extra-{col_name}"),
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
        ).filter(pl.col(ClaimExtraItem.extra_cost) > 0.0)
        frames.append(frame.collect())

    return pl.concat(frames) if frames else pl.DataFrame(schema=ClaimExtraItem.SCHEMA)


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.84b04b6c-29fe-4c1b-a313-736ffada1437",
        checks=ClaimExtraItem.checks(),
    ),
    bmw_enriched=Input("ri.foundry.main.dataset.7a077fd4-08bb-47ac-8924-b0ee16085ea6"),
)
def compute(output_dataset: LightweightOutput, bmw_enriched: LightweightInput):
    result = _build_extra_items(
        bmw_enriched.polars(lazy=True),
        _BMW_EXTRA_COLS,
    )
    output_dataset.write_table(result)
