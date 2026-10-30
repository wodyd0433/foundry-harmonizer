"""Warranty Claim ``technical_factor``(claim 단위 TF) 산정용 공통 순수 함수.

규칙
----
- TF는 0~1 비율로 저장한다 (Claim Part/Labor Item ``technical_factor``와 동일 단위,
  shared property ``technical_factor``).
- claim 안의 TF가 단일값이면 그 값을 쓴다.
- 라인별 TF가 섞여 있으면 실효 TF(= TF 적용 비용 합 / 원 비용 합)를 쓴다.
- 분모가 0/null 이거나 결과가 NaN/inf 이면 null 로 둔다 (Ontology sync 가 NaN 을 거부).
"""

import polars as pl

# 라인 TF 최소/최대 차이가 이 값 이하이면 단일 TF 로 본다 (부동소수 잡음 허용).
UNIFORM_TF_TOLERANCE = 1e-6


def finite_or_null(expr: pl.Expr) -> pl.Expr:
    """NaN/inf 를 null 로 바꾼다."""
    return pl.when(expr.is_finite()).then(expr).otherwise(None).cast(pl.Float64)


def effective_tf_expr(cost_tf: pl.Expr, cost: pl.Expr) -> pl.Expr:
    """실효 TF = cost_tf / cost. cost 가 0/null 이거나 cost_tf 가 null 이면 null."""
    valid = cost.is_not_null() & (cost != 0) & cost_tf.is_not_null()
    return finite_or_null(pl.when(valid).then(cost_tf / cost).otherwise(None))


def percent_to_ratio_expr(percent: pl.Expr) -> pl.Expr:
    """% 단위 TF(예: 45)를 0~1 비율(0.45)로 바꾼다."""
    return finite_or_null(percent.cast(pl.Float64, strict=False) / 100.0)


def negotiated_or_effective_tf_expr(
    negotiated_tf: pl.Expr,
    post_tf_cost: pl.Expr,
    gross_cost: pl.Expr,
) -> pl.Expr:
    """VW 계열: 협의 TF율이 있으면 그 값, 없으면 실효 TF(post-TF 비용 / TF=100 비용)."""
    return finite_or_null(
        pl.when(negotiated_tf.is_not_null())
        .then(negotiated_tf.cast(pl.Float64))
        .otherwise(effective_tf_expr(post_tf_cost, gross_cost))
    )


def line_tf_bounds_exprs(tf: pl.Expr, prefix: str) -> list[pl.Expr]:
    """group_by().agg() 안에서 라인 TF 의 min/max 를 구한다.

    결과 컬럼: ``{prefix}_tf_min``, ``{prefix}_tf_max``. null 라인은 무시된다.
    """
    tf = tf.cast(pl.Float64, strict=False)
    return [
        tf.min().alias(f"{prefix}_tf_min"),
        tf.max().alias(f"{prefix}_tf_max"),
    ]


LINE_TF_PREFIX = "_line"
LINE_TF_MIN = f"{LINE_TF_PREFIX}_tf_min"
LINE_TF_MAX = f"{LINE_TF_PREFIX}_tf_max"


def item_tf_bounds(
    item_frames,
    claim_key: str = "claim_pk",
    tf_col: str = "technical_factor",
):
    """Claim Labor/Part/Extra Item 들의 라인 TF min/max 를 claim 단위로 구한다.

    입력은 모두 DataFrame 이거나 모두 LazyFrame 이어야 한다.
    결과 컬럼: ``claim_key``, ``LINE_TF_MIN``, ``LINE_TF_MAX``.
    """
    stacked = pl.concat(
        [
            frame.select(
                pl.col(claim_key),
                pl.col(tf_col).cast(pl.Float64, strict=False).alias(tf_col),
            )
            for frame in item_frames
        ],
        how="vertical",
    )
    return stacked.group_by(claim_key).agg(*line_tf_bounds_exprs(pl.col(tf_col), LINE_TF_PREFIX))


def uniform_or_effective_tf_expr(
    tf_min: pl.Expr,
    tf_max: pl.Expr,
    cost_tf: pl.Expr,
    cost: pl.Expr,
) -> pl.Expr:
    """라인 TF 가 단일값이면 그 값, 혼재/미상이면 실효 TF."""
    uniform = (
        tf_min.is_not_null()
        & tf_max.is_not_null()
        & ((tf_max - tf_min).abs() <= UNIFORM_TF_TOLERANCE)
    )
    return finite_or_null(
        pl.when(uniform).then(tf_min).otherwise(effective_tf_expr(cost_tf, cost))
    )
