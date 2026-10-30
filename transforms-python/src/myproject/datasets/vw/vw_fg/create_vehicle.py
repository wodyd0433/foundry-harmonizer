"""VW FG Vehicle — VW Claims Initial → 표준 Vehicle 스키마.

VIN별 고유 레코드 추출. VW FG 에는 차량 상세 정보 (model_year 등) 가
없으므로 대부분 null.
엔진: Lightweight (Polars). Rule D-1.
"""
import polars as pl
from transforms.api import transform, Input, Output

from myproject.datasets.vw.vw_fg import _constants as C
from myproject.schemas.vehicle import Vehicle

# VIN 10번째 문자 → Model Year 매핑 (ISO 3779 표준)
VIN_YEAR_MAP = {
    "A": "2010", "B": "2011", "C": "2012", "D": "2013", "E": "2014",
    "F": "2015", "G": "2016", "H": "2017", "J": "2018", "K": "2019",
    "L": "2020", "M": "2021", "N": "2022", "P": "2023", "R": "2024",
    "S": "2025", "T": "2026", "V": "2027", "W": "2028", "X": "2029",
    "Y": "2030", "1": "2001", "2": "2002", "3": "2003", "4": "2004",
    "5": "2005", "6": "2006", "7": "2007", "8": "2008", "9": "2009",
}


@transform.using(
    source=Input("ri.foundry.main.dataset.fb1b45e7-34ef-46ea-929b-1cae7f35d63d"),
    output=Output("ri.foundry.main.dataset.fcfa0c0b-4d51-4342-bac4-5efed923c25f", checks=Vehicle.checks("VW FG")),
)
def compute(source, output):
    df = source.polars(lazy=True)

    # 완전 중복 제거 + null VIN 필터 + Credit 인보이스 제외
    df = df.unique().filter(
        pl.col("vin").is_not_null()
        & (pl.col("vin") != "")
        & (pl.col("invoice_type") == C.DEBIT_INVOICE_TYPE)
    )

    # customer_id 사전 계산 (VIN별 group_by 전에 미리 계산)
    df = df.with_columns(C.customer_id_expr().alias("customer_id"))

    # VIN별 고유 레코드 — 가장 최근 repair_date 기준 첫 행
    result = (
        df.sort("repair_date", descending=True)
        .group_by("vin")
        .first()
        .select(
            pl.col("vin").alias(Vehicle.vin),
            pl.col("customer_id").alias(Vehicle.customer_id),
            pl.col("project").alias(Vehicle.project),
            # VIN 10번째 문자에서 Model Year 추출 (ISO 3779)
            pl.col("vin").str.slice(9, 1).replace_strict(VIN_YEAR_MAP, default=None).alias(Vehicle.model_year),
            pl.col("sales_model").alias(Vehicle.model),
            pl.col("production_date").alias(Vehicle.assembly_date),
            pl.col("register_install_date").alias(Vehicle.warranty_start_date),
            pl.lit(None, dtype=pl.Date).alias(Vehicle.sold_date),
            pl.lit(None, dtype=pl.Date).alias(Vehicle.customer_delivery_date),
        )
    )

    output.write_table(result)
