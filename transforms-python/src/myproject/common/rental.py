"""Pure Rental helpers. Do not fill unknown days, costs or TF with zero/one."""
import polars as pl

from myproject.schemas.rental import Rental

RENTAL_TYPES = {"REPLACEMENT_VEHICLE", "TAXI", "PICKUP_DELIVERY", "UNKNOWN"}
DAYS_BASES = {"ACTUAL_PERIOD", "REPORTED", "DERIVED_REPAIR_PERIOD", "UNKNOWN"}
CUSTOMERS = {"PAG", "PSA", "FCA"}
CONTEXT_COLS = ["claim_pk", "repair_event_pk", "vin", "customer_id", "project"]


def claim_context(claims, customer):
    df = claims.filter(pl.col("customer_id") == customer)
    if df["claim_pk"].null_count() or df["claim_pk"].n_unique() != df.height:
        raise ValueError("Rental requires unique non-null warranty claim keys")
    return df


def attach_claim_context(df, claims, customer):
    context = claim_context(claims, customer).select(CONTEXT_COLS)
    # Inner join: evidence without a matching warranty claim is excluded by design.
    return df.join(context, on="claim_pk", how="inner", validate="m:1")


def finish_rentals(df, tie_cols=()):
    for col, dtype in Rental.SCHEMA.items():
        if col not in df.columns:
            df = df.with_columns(pl.lit(None, dtype=dtype).alias(col))
    df = df.with_columns([pl.col(c).cast(t, strict=False) for c, t in Rental.SCHEMA.items()])
    df = df.with_columns(
        pl.when(pl.col("rental_days").is_finite() & (pl.col("rental_days") >= 0))
        .then(pl.col("rental_days")).otherwise(None).alias("rental_days"),
        *[pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c)
          for c in ["rental_cost", "exchange_rate_to_usd", "technical_factor"]],
    ).with_columns(
        pl.when(pl.col("rental_days").is_null()).then(pl.lit("UNKNOWN"))
        .otherwise(pl.col("rental_days_basis")).alias("rental_days_basis"),
        (pl.col("rental_cost") * pl.col("exchange_rate_to_usd")).alias("rental_cost_usd"),
    ).with_columns(
        pl.when(pl.col("rental_days") > 0)
        .then(pl.col("rental_cost_usd") / pl.col("rental_days"))
        .otherwise(None).alias("daily_rate_usd")
    )
    order = list(dict.fromkeys([
        "claim_pk", "rental_start_date", "rental_end_date", "rental_type", "rental_class",
        *tie_cols, "rental_reason_code", "rental_reason_text", "rental_days", "rental_cost",
    ]))
    df = df.sort(order, nulls_last=True).with_columns(
        pl.col("claim_pk").cum_count().over("claim_pk").cast(pl.Int64).alias("rental_seq")
    ).with_columns(
        pl.concat_str(
            [pl.col("claim_pk"), pl.lit("RENTAL"), pl.col("rental_seq").cast(pl.String)],
            separator="-",
        ).alias("rental_pk")
    ).select(Rental.SCHEMA.names())
    if df["claim_pk"].null_count() or df["rental_pk"].n_unique() != df.height:
        raise ValueError("Rental identity is null or duplicated")
    if not set(df["customer_id"].to_list()).issubset(CUSTOMERS):
        raise ValueError("Unexpected Rental customer")
    if not set(df["rental_type"].to_list()).issubset(RENTAL_TYPES):
        raise ValueError("Unexpected Rental type")
    if not set(df["rental_days_basis"].to_list()).issubset(DAYS_BASES):
        raise ValueError("Unexpected Rental days basis")
    return df
