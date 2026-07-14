"""Volvo Claim Extra Item — two rows per claim (handling + markup costs).

Each claim produces up to two extra item rows:
  1. handling: handling_cost
  2. markup: markup_cost
Currency is USD → exchange_rate_to_usd = 1.0.
TF-applied costs: pre-computed at row level in union, then summed.
EV uses failing_part as part key; PHEV uses fitted_part.
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.claim_extra_item import ClaimExtraItem
from ._union_ev_phev import union_ev_phev


def _build_extra_row(df, cost_col: str, cost_tf_col: str, extra_code: str):
    """Build extra item rows for a given cost column and code."""
    exchange_rate = pl.lit(1.0)
    return (
        df.filter(pl.col(cost_col).is_not_null() & (pl.col(cost_col) > 0.0))
        .select(
            pl.concat_str([
                pl.lit(Customer.VOLVO + "-"),
                pl.col("vin"),
                pl.lit("-"),
                pl.col("claim_number"),
                pl.lit("-"),
                pl.col("period"),
                pl.lit("-"),
                pl.col("project").fill_null(""),
                pl.lit("-"),
                pl.col("part_key").fill_null(""),
                pl.lit("-" + extra_code),
            ]).alias(ClaimExtraItem.claim_extra_item_pk),
            pl.concat_str([
                pl.lit(Customer.VOLVO + "-"),
                pl.col("vin"),
                pl.lit("-"),
                pl.col("claim_number"),
                pl.lit("-"),
                pl.col("period"),
                pl.lit("-"),
                pl.col("project").fill_null(""),
            ]).alias(ClaimExtraItem.claim_pk),
            pl.col("vin").alias(ClaimExtraItem.vin),
            pl.lit(Customer.VOLVO).alias(ClaimExtraItem.customer_id),
            pl.lit(extra_code).alias(ClaimExtraItem.extra_code),
            pl.col("part_desc").alias(ClaimExtraItem.extra_description),
            pl.col(cost_col).alias(ClaimExtraItem.extra_cost),
            pl.col("currency").alias(ClaimExtraItem.currency_code),
            exchange_rate.alias(ClaimExtraItem.exchange_rate_to_usd),
            (pl.col(cost_col) * exchange_rate).alias(ClaimExtraItem.extra_cost_usd),
            pl.col("invoiceDate").alias(ClaimExtraItem.paid_date),
            pl.col("tf").alias(ClaimExtraItem.technical_factor),
            pl.col(cost_tf_col).alias(ClaimExtraItem.extra_cost_tf),
            (pl.col(cost_tf_col) * exchange_rate).alias(ClaimExtraItem.extra_cost_usd_tf),
            pl.col("project").alias(ClaimExtraItem.project),
            pl.lit("Module").alias(ClaimExtraItem.component),
        )
    )


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.39d6e458-b070-4c9e-8ad9-c79bdcf640d3",
        checks=ClaimExtraItem.checks(),
    ),
    volvo_ev=Input("ri.foundry.main.dataset.d5b4aeb3-95c5-4e28-aa56-8e7e6aeb0c3e"),
    volvo_phev=Input("ri.foundry.main.dataset.2bd7cda5-ffc1-4e4e-8bf4-e7ea5e77a4cf"),
)
def compute(output_dataset: LightweightOutput, volvo_ev: LightweightInput, volvo_phev: LightweightInput):
    unified = union_ev_phev(volvo_ev, volvo_phev)

    # Normalize part key/desc: EV uses failing_part, PHEV uses fitted_part
    unified = unified.with_columns(
        pl.when(pl.col("source") == "EV")
        .then(pl.col("failing_part"))
        .otherwise(pl.col("fitted_part"))
        .alias("part_key"),
        pl.when(pl.col("source") == "EV")
        .then(pl.col("failing_part_desc"))
        .otherwise(pl.col("fitted_part_desc"))
        .alias("part_desc"),
    )

    # Group by vin+claim_number+period+project+part_key: sum costs
    df = (
        unified
        .group_by("vin", "claim_number", "period", "project", "part_key")
        .agg(
            pl.col("handling_cost").fill_null(0.0).sum(),
            pl.col("markup_cost").fill_null(0.0).sum(),
            # Pre-computed TF costs
            pl.col("handling_cost_tf").fill_null(0.0).sum(),
            pl.col("markup_cost_tf").fill_null(0.0).sum(),
            pl.first("part_desc"),
            pl.first("currency"),
            pl.first("invoiceDate"),
            pl.first("tf"),
        )
    )

    handling_rows = _build_extra_row(df, "handling_cost", "handling_cost_tf", "handling")
    markup_rows = _build_extra_row(df, "markup_cost", "markup_cost_tf", "markup")

    result = pl.concat([handling_rows, markup_rows]).collect()

    result = result.with_columns(pl.col("^.*cost.*$").round(2))
    output_dataset.write_table(result)
