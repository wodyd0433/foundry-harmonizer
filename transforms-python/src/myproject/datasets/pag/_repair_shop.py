"""PAG Repair Shop 계열 transform이 공유하는 조립 로직.

Repair Shop(전체 기간)과 Repair Shop Yearly Cost(연도별)는 group_by 키만 다르고
정비소 속성 추출과 지표 계산이 동일하다. 두 파일에 같은 식을 복사하면 한쪽만
수정되어 값이 어긋나므로 여기서 한 번만 정의한다.

Common Table의 grain
--------------------
`[Common] Concat Analysed & Nonrequested`는 (vin, claimNo, debit_note_number)
기준으로 1행 = 1 warranty claim이다(실측 12,248행 = 12,248 claim grain). 따라서
claim 단위 비용을 다시 합칠 필요 없이 행 단위로 바로 집계하면 된다.

그럼에도 claim_count를 행 수가 아니라 claim_pk의 n_unique로 세는 이유는, upstream
grain이 나중에 바뀌어도 Warranty Claim 객체의 건수와 어긋나지 않게 하기 위해서다.
claimNo만으로는 유일하지 않다(실측 distinct claimNo 11,722 < claim grain 12,248).
"""

import polars as pl

from ...schemas._cost_metrics import MODULE_QTY, MODULE_QTY_SUM, aggregation_exprs
from ._pk import REPAIR_YEAR, pag_claim_pk_expr, pag_repair_date_expr

# 집계용 임시 컬럼. 최종 select에서 떨어진다.
CLAIM_PK = "_claim_pk"
REPAIR_DATE = "_repair_date"


def prepare(cm: pl.DataFrame) -> pl.DataFrame:
    """Common Table에 claim_pk와 파싱된 수리일을 붙인다."""
    return cm.with_columns(
        pag_claim_pk_expr().alias(CLAIM_PK),
        pag_repair_date_expr().alias(REPAIR_DATE),
    )


def with_repair_year(cm: pl.DataFrame) -> pl.DataFrame:
    """수리일에서 연도를 뽑는다. 연도를 알 수 없는 행은 제외한다.

    repair_year가 null이면 PK가 null이 되어 primary key expectation이 실패한다.
    회계연도(service_date)는 실측 53%가 비어 있어 쓸 수 없고, repairStartDate는
    0.3%만 비어 있으므로 수리일 기준으로 연도를 만든다.
    """
    return cm.with_columns(
        pl.col(REPAIR_DATE).dt.year().cast(pl.Int32).alias(REPAIR_YEAR),
    ).filter(pl.col(REPAIR_YEAR).is_not_null())


def shop_attribute_exprs() -> list[pl.Expr]:
    """정비소 속성. 딜러 마스터 조인이 실패한 행이 섞일 수 있어 첫 non-null을 쓴다."""
    return [
        pl.col("dealer_name").drop_nulls().first().alias("repair_shop_name"),
        pl.col("region").drop_nulls().first().alias("region"),
        pl.col("country_ISO_alpha2").drop_nulls().first().alias("country_ISO_alpha2"),
        pl.col("country_name").drop_nulls().first().alias("country_name"),
        pl.col("city").drop_nulls().first().alias("city"),
        pl.col("address").drop_nulls().first().alias("address"),
        # Common Table의 location은 이미 '{lat},{lng}' 형식이라 그대로 통과시킨다.
        pl.col("location").drop_nulls().first().alias("location"),
    ]


def measure_exprs() -> list[pl.Expr]:
    """건수/수량/기간 지표와 비용 지표."""
    return [
        pl.col(CLAIM_PK).n_unique().alias("claim_count"),
        pl.col(MODULE_QTY).sum().alias(MODULE_QTY_SUM),
        pl.col(REPAIR_DATE).min().alias("first_repair_date"),
        pl.col(REPAIR_DATE).max().alias("last_repair_date"),
        *aggregation_exprs(),
    ]


def year_boundary_exprs() -> list[pl.Expr]:
    """온톨로지 Event 기간으로 쓸 연도 시작/종료 시각.

    Date가 아니라 Timestamp다. Event start/end time capability는 Timestamp 속성만
    받아서, Date로 두면 Ontology Manager의 dropdown에 아예 나타나지 않는다.
    종료 시각은 해당 연도의 마지막 순간(12/31 23:59:59)으로 두어, 타임라인 커서가
    그 해 안에 있는 동안 계속 활성으로 보이게 한다.

    pl.datetime(expr, ...)은 polars 버전에 따라 동작이 달라 문자열 조립으로 만든다.
    """
    year = pl.col(REPAIR_YEAR).cast(pl.Utf8)
    fmt = "%Y-%m-%d %H:%M:%S"
    return [
        pl.concat_str([year, pl.lit("-01-01 00:00:00")]).str.to_datetime(fmt).alias("year_start_date"),
        pl.concat_str([year, pl.lit("-12-31 23:59:59")]).str.to_datetime(fmt).alias("year_end_date"),
    ]
