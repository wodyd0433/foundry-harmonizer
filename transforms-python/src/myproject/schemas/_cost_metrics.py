"""Repair Shop 계열 데이터셋이 공유하는 비용 지표 정의.

Repair Shop(전체 기간)과 Repair Shop Yearly Cost(연도별)는 grain만 다를 뿐
비용 지표 컬럼은 완전히 동일하다. 두 파일에 같은 목록을 손으로 적으면 한쪽만
수정되어 조용히 어긋나므로(`pag/_pk.py`의 claim_pk 사고와 같은 유형) 컬럼 이름,
원본 매핑, 집계식을 모두 이 모듈이 소유한다.

컬럼 규칙
--------
avg_{base}_cost_{scale}            claim 1건당 평균 비용
avg_{base}_cost_{scale}_per_part   claim별 (비용 / invoiced_module_qty)의 평균
sum_{base}_cost_{scale}            기간 내 비용 합계

base   part | labor | handling | landing | total
scale  usd     고객이 청구한 금액을 USD로 환산한 값       (Common Table의 *_origin_usd)
       usd_tf  위 금액에 TF를 적용한 자사 분담 금액       (Common Table의 *_sum_usd)

per_part 정의
------------
    avg_{...}_per_part = mean(비용 / invoiced_module_qty)
                       ≠ sum(비용) / sum(invoiced_module_qty)

전자는 claim 1건이 1표(모듈 11개 교체 claim과 1개 교체 claim이 동등 가중),
후자는 모듈 1개가 1표다. 요구사항이 "나눈 값들의 average"이므로 전자를 쓴다.
후자(pooled 단가)가 필요해질 때를 대비해 sum_* 컬럼과 invoiced_module_qty_sum을
함께 저장하므로, 재빌드 없이 다운스트림에서 계산할 수 있다.

통화 주의
--------
Common Table의 원 통화 컬럼(material_origin 등)은 KRW/EUR 등이 섞여 있어 평균을
내면 의미가 없다. 이 모듈은 USD 환산 컬럼만 사용한다.
"""

import polars as pl

# ---------------------------------------------------------------------------
# 컬럼 이름 규칙
# ---------------------------------------------------------------------------
COST_BASES = ("part", "labor", "handling", "landing", "total")
COST_SCALES = ("usd", "usd_tf")

MODULE_QTY = "invoiced_module_qty"
MODULE_QTY_SUM = "invoiced_module_qty_sum"


def avg_name(base: str, scale: str) -> str:
    return f"avg_{base}_cost_{scale}"


def per_part_name(base: str, scale: str) -> str:
    return f"avg_{base}_cost_{scale}_per_part"


def sum_name(base: str, scale: str) -> str:
    return f"sum_{base}_cost_{scale}"


# ---------------------------------------------------------------------------
# Common Table 원본 매핑
# ---------------------------------------------------------------------------
# total/usd만 예외다. Common Table에 total_origin_usd 컬럼이 없어서 네 항목을
# 더해 만든다. create_warranty_table.py의 total_cost 정의와 같은 규칙이다.
SOURCE_COLUMNS: dict[tuple[str, str], str] = {
    ("part", "usd"): "material_origin_usd",
    ("part", "usd_tf"): "material_sum_usd",
    ("labor", "usd"): "wage_origin_usd",
    ("labor", "usd_tf"): "wage_sum_usd",
    ("handling", "usd"): "handling_origin_usd",
    ("handling", "usd_tf"): "handling_sum_usd",
    ("landing", "usd"): "landing_origin_usd",
    ("landing", "usd_tf"): "landing_sum_usd",
    ("total", "usd_tf"): "total_sum_usd",
}

TOTAL_USD_PARTS = (
    "wage_origin_usd",
    "material_origin_usd",
    "handling_origin_usd",
    "landing_origin_usd",
)

# Common Table에서 이 모듈이 읽는 전체 컬럼. 상위 transform이 select할 때 쓴다.
SOURCE_INPUT_COLUMNS = tuple(sorted({*SOURCE_COLUMNS.values(), *TOTAL_USD_PARTS, MODULE_QTY}))


def source_expr(base: str, scale: str) -> pl.Expr:
    """Common Table 한 행(= claim 1건)의 비용 값."""
    if (base, scale) == ("total", "usd"):
        return pl.sum_horizontal([pl.col(c) for c in TOTAL_USD_PARTS])
    return pl.col(SOURCE_COLUMNS[(base, scale)])


def _per_part_expr(base: str, scale: str) -> pl.Expr:
    """비용 / 교체 모듈 수량. 수량이 0 이하이거나 null이면 null로 두어 평균에서 제외한다."""
    qty = pl.col(MODULE_QTY)
    return (
        pl.when(qty.is_not_null() & (qty > 0))
        .then(source_expr(base, scale) / qty)
        .otherwise(None)
    )


# ---------------------------------------------------------------------------
# 스키마 / 집계식
# ---------------------------------------------------------------------------
def cost_schema() -> dict[str, pl.DataType]:
    """비용 지표 컬럼의 스키마 조각. avg → per_part → sum 순서로 고정한다."""
    schema: dict[str, pl.DataType] = {}
    for name_fn in (avg_name, per_part_name, sum_name):
        for base in COST_BASES:
            for scale in COST_SCALES:
                schema[name_fn(base, scale)] = pl.Float64
    return schema


COST_COLUMN_NAMES = tuple(cost_schema().keys())


def aggregation_exprs() -> list[pl.Expr]:
    """group_by(...).agg(*aggregation_exprs()) 형태로 사용한다."""
    exprs: list[pl.Expr] = []
    for base in COST_BASES:
        for scale in COST_SCALES:
            exprs.append(source_expr(base, scale).mean().alias(avg_name(base, scale)))
    for base in COST_BASES:
        for scale in COST_SCALES:
            exprs.append(_per_part_expr(base, scale).mean().alias(per_part_name(base, scale)))
    for base in COST_BASES:
        for scale in COST_SCALES:
            exprs.append(source_expr(base, scale).sum().alias(sum_name(base, scale)))
    return exprs


# ---------------------------------------------------------------------------
# Warranty Claim(온톨로지 테이블) 원본 매핑
# ---------------------------------------------------------------------------
# Common Table 같은 상세 원천이 없는 고객사는 Warranty Claim에서 정비소 지표를
# 집계한다. Warranty Claim은 handling/landing을 extra_cost 하나로 합쳐 들고 있어
# 두 base는 채울 수 없고(total에는 포함되어 있다), 교체 모듈 수량이 없어 per_part
# 지표도 채울 수 없다. 채우지 못하는 컬럼은 null로 두어 "값이 0"과 구분한다.
CLAIM_SOURCE_COLUMNS: dict[tuple[str, str], str] = {
    ("part", "usd"): "part_cost_usd",
    ("part", "usd_tf"): "part_cost_usd_tf",
    ("labor", "usd"): "labor_cost_usd",
    ("labor", "usd_tf"): "labor_cost_usd_tf",
    ("total", "usd"): "total_cost_usd",
    ("total", "usd_tf"): "total_cost_usd_tf",
}


def claim_aggregation_exprs() -> list[pl.Expr]:
    """Warranty Claim에서 채울 수 있는 비용 지표만 집계한다.

    group_by(...).agg(*claim_aggregation_exprs()) 형태로 사용하고, 나머지 컬럼은
    claim_null_cost_columns()로 이어서 붙인다.
    """
    exprs: list[pl.Expr] = []
    for (base, scale), column in CLAIM_SOURCE_COLUMNS.items():
        exprs.append(pl.col(column).mean().alias(avg_name(base, scale)))
        exprs.append(pl.col(column).sum().alias(sum_name(base, scale)))
    return exprs


def claim_null_cost_columns() -> list[pl.Expr]:
    """Warranty Claim으로 채울 수 없는 비용 지표를 null 컬럼으로 만든다.

    집계 컨텍스트에서 리터럴을 쓰지 않도록 group_by 이후 with_columns에서 붙인다.
    """
    filled = {avg_name(base, scale) for base, scale in CLAIM_SOURCE_COLUMNS} | {
        sum_name(base, scale) for base, scale in CLAIM_SOURCE_COLUMNS
    }
    return [
        pl.lit(None, dtype=pl.Float64).alias(name)
        for name in COST_COLUMN_NAMES
        if name not in filled
    ]


def round_cost_columns(df: pl.DataFrame, decimals: int = 4) -> pl.DataFrame:
    """부동소수 잡음을 제거한다. 기존 transform들과 같은 자릿수를 쓴다."""
    return df.with_columns([pl.col(c).round(decimals) for c in COST_COLUMN_NAMES])
