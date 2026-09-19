"""Pure Claim Mobility Item helpers.

Do not fill unknown days, costs or TF with zero/one.
"""
import polars as pl

from myproject.schemas.claim_mobility_item import ClaimMobilityItem

MOBILITY_TYPES = {"REPLACEMENT_VEHICLE", "TAXI", "PICKUP_DELIVERY", "UNKNOWN"}
DAYS_BASES = {"ACTUAL_PERIOD", "REPORTED", "DERIVED_REPAIR_PERIOD", "UNKNOWN"}
CUSTOMERS = {"PAG", "PSA", "FCA"}
CONTEXT_COLS = ["claim_pk", "repair_event_pk", "vin", "customer_id", "project"]


def claim_context(claims, customer):
    df = claims.filter(pl.col("customer_id") == customer)
    if df["claim_pk"].null_count() or df["claim_pk"].n_unique() != df.height:
        raise ValueError("Claim Mobility Item requires unique non-null warranty claim keys")
    return df


def attach_claim_context(df, claims, customer):
    context = claim_context(claims, customer).select(CONTEXT_COLS)
    # Inner join: evidence without a matching warranty claim is excluded by design.
    return df.join(context, on="claim_pk", how="inner", validate="m:1")


def finish_mobility_items(df, tie_cols=()):
    for col, dtype in ClaimMobilityItem.SCHEMA.items():
        if col not in df.columns:
            df = df.with_columns(pl.lit(None, dtype=dtype).alias(col))
    df = df.with_columns([pl.col(c).cast(t, strict=False) for c, t in ClaimMobilityItem.SCHEMA.items()])
    df = df.with_columns(
        pl.when(pl.col("mobility_days").is_finite() & (pl.col("mobility_days") >= 0))
        .then(pl.col("mobility_days")).otherwise(None).alias("mobility_days"),
        *[pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c)
          for c in ["mobility_cost", "exchange_rate_to_usd", "technical_factor"]],
    ).with_columns(
        pl.when(pl.col("mobility_days").is_null()).then(pl.lit("UNKNOWN"))
        .otherwise(pl.col("mobility_days_basis")).alias("mobility_days_basis"),
        (pl.col("mobility_cost") * pl.col("exchange_rate_to_usd")).alias("mobility_cost_usd"),
    ).with_columns(
        pl.when(pl.col("mobility_days") > 0)
        .then(pl.col("mobility_cost_usd") / pl.col("mobility_days"))
        .otherwise(None).alias("daily_rate_usd")
    )
    order = list(dict.fromkeys([
        "claim_pk", "mobility_start_date", "mobility_end_date", "mobility_type", "mobility_class",
        *tie_cols, "mobility_reason_code", "mobility_reason_text", "mobility_days", "mobility_cost",
    ]))
    df = df.sort(order, nulls_last=True).with_columns(
        pl.col("claim_pk").cum_count().over("claim_pk").cast(pl.Int64).alias("mobility_seq")
    ).with_columns(
        pl.concat_str(
            [pl.col("claim_pk"), pl.lit("MOBILITY"), pl.col("mobility_seq").cast(pl.String)],
            separator="-",
        ).alias("claim_mobility_item_pk")
    ).select(ClaimMobilityItem.SCHEMA.names())
    if df["claim_pk"].null_count() or df["claim_mobility_item_pk"].n_unique() != df.height:
        raise ValueError("Claim Mobility Item identity is null or duplicated")
    if not set(df["customer_id"].to_list()).issubset(CUSTOMERS):
        raise ValueError("Unexpected Claim Mobility Item customer")
    if not set(df["mobility_type"].to_list()).issubset(MOBILITY_TYPES):
        raise ValueError("Unexpected Claim Mobility Item type")
    if not set(df["mobility_days_basis"].to_list()).issubset(DAYS_BASES):
        raise ValueError("Unexpected Claim Mobility Item days basis")
    return df
