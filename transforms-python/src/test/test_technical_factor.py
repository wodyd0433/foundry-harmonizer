import math

import polars as pl

from myproject.common.technical_factor import (
    LINE_TF_MAX,
    LINE_TF_MIN,
    effective_tf_expr,
    item_tf_bounds,
    negotiated_or_effective_tf_expr,
    percent_to_ratio_expr,
    uniform_or_effective_tf_expr,
)


def test_effective_tf_handles_zero_null_and_nan():
    df = pl.DataFrame(
        {
            "cost_tf": [50.0, 10.0, None, 1.0, float("nan")],
            "cost": [100.0, 0.0, 100.0, None, 1.0],
        }
    )
    out = df.select(effective_tf_expr(pl.col("cost_tf"), pl.col("cost")).alias("tf"))["tf"].to_list()
    assert out == [0.5, None, None, None, None]


def test_percent_to_ratio():
    out = pl.DataFrame({"p": [45.0, None]}).select(percent_to_ratio_expr(pl.col("p")))["p"].to_list()
    assert out == [0.45, None]


def test_negotiated_or_effective_tf():
    df = pl.DataFrame(
        {
            "neg": [0.6, None, None],
            "post": [80.0, 30.0, 10.0],
            "gross": [100.0, 100.0, 0.0],
        }
    )
    out = df.select(
        negotiated_or_effective_tf_expr(pl.col("neg"), pl.col("post"), pl.col("gross")).alias("tf")
    )["tf"].to_list()
    assert out[0] == 0.6
    assert math.isclose(out[1], 0.3)
    assert out[2] is None


def test_item_tf_bounds_uniform_and_mixed():
    labor = pl.DataFrame({"claim_pk": ["A", "B"], "technical_factor": [0.5, 0.5]})
    part = pl.DataFrame({"claim_pk": ["A", "B"], "technical_factor": [0.5, 0.8]})
    extra = pl.DataFrame({"claim_pk": ["A"], "technical_factor": [None]}, schema={"claim_pk": pl.Utf8, "technical_factor": pl.Float64})
    bounds = item_tf_bounds([labor, part, extra]).sort("claim_pk")
    claims = pl.DataFrame(
        {"claim_pk": ["A", "B"], "total_cost_tf": [50.0, 65.0], "total_cost": [100.0, 100.0]}
    ).join(bounds, on="claim_pk", how="left")
    out = claims.select(
        uniform_or_effective_tf_expr(
            pl.col(LINE_TF_MIN), pl.col(LINE_TF_MAX), pl.col("total_cost_tf"), pl.col("total_cost")
        ).alias("tf")
    )["tf"].to_list()
    # A: 라인 TF 단일(0.5) → 0.5, B: 혼재(0.5/0.8) → 실효 65/100
    assert out[0] == 0.5
    assert math.isclose(out[1], 0.65)


def test_uniform_or_effective_without_line_tf_falls_back_to_effective():
    df = pl.DataFrame(
        {"mn": [None], "mx": [None], "ctf": [30.0], "c": [60.0]},
        schema={"mn": pl.Float64, "mx": pl.Float64, "ctf": pl.Float64, "c": pl.Float64},
    )
    out = df.select(
        uniform_or_effective_tf_expr(pl.col("mn"), pl.col("mx"), pl.col("ctf"), pl.col("c")).alias("tf")
    )["tf"].to_list()
    assert out == [0.5]
