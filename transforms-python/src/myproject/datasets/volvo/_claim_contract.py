"""Shared Volvo claim-grain expressions."""

import polars as pl


def volvo_part_key_expr() -> pl.Expr:
    """Return the source-specific part identifier."""
    return (
        pl.when(pl.col("source") == "EV")
        .then(pl.col("failing_part"))
        .otherwise(pl.col("fitted_part"))
        .alias("part_key")
    )


def volvo_part_desc_expr() -> pl.Expr:
    """Return the source-specific part description."""
    return (
        pl.when(pl.col("source") == "EV")
        .then(pl.col("failing_part_desc"))
        .otherwise(pl.col("fitted_part_desc"))
        .alias("part_desc")
    )


def volvo_claim_pk_expr() -> pl.Expr:
    """Return the Volvo part-grain warranty claim primary key.

    A missing part key intentionally propagates null so the Warranty Claim
    primary-key expectation fails instead of silently dropping or coalescing cost.
    """
    return pl.concat_str(
        [
            pl.lit("VOLVO-"),
            pl.col("vin"),
            pl.lit("-"),
            pl.col("claim_number"),
            pl.lit("-"),
            pl.col("period"),
            pl.lit("-"),
            pl.col("project").fill_null(""),
            pl.lit("-"),
            pl.col("part_key"),
        ]
    )


def volvo_voc_expr() -> pl.Expr:
    """Map Volvo claim category to its VOC authorization code."""
    return (
        pl.when(pl.col("claim_category") == "General")
        .then(pl.lit("VOCAUT001"))
        .when(pl.col("claim_category") == "Specific")
        .then(pl.lit("VOCAUT007"))
        .otherwise(pl.lit(None, dtype=pl.Utf8))
    )
