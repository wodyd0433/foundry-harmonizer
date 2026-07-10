"""VW FG Vehicle — VW Claims Initial → 표준 Vehicle 스키마.

VIN별 고유 레코드 추출. VW FG 에는 차량 상세 정보 (model_year 등) 가
없으므로 대부분 null.
엔진: Lightweight (Polars). Rule D-1.
"""
import polars as pl
from transforms.api import transform, Input, Output

from myproject.datasets.vw.vw_fg import _constants as C
from myproject.schemas.customer import Customer
from myproject.schemas.vehicle import Vehicle


@transform.using(
    source=Input(C.VW_CLAIMS_INITIAL_RID),
    output=Output(C.OUTPUT_VEHICLE, checks=Vehicle.checks("VW FG")),
)
def compute(source, output):
    df = source.polars(lazy=True)

    # 완전 중복 제거 + null VIN 필터
    df = df.unique().filter(
        pl.col("vin").is_not_null() & (pl.col("vin") != "")
    )

    # VIN별 고유 레코드 — 가장 최근 repair_date 기준 첫 행
    result = (
        df.sort("repair_date", descending=True)
        .group_by("vin")
        .first()
        .select(
            pl.col("vin").alias(Vehicle.vin),
            pl.lit(Customer.VW).alias(Vehicle.customer_id),
            pl.col("project").alias(Vehicle.project),
            # VW FG 에서 제공되지 않는 Vehicle 정보 (null)
            pl.lit(None, dtype=pl.Utf8).alias(Vehicle.model_year),
            pl.lit(None, dtype=pl.Utf8).alias(Vehicle.model),
            pl.col("production_date").alias(Vehicle.assembly_date),
            pl.col("register_install_date").alias(Vehicle.warranty_start_date),
            pl.lit(None, dtype=pl.Date).alias(Vehicle.sold_date),
            pl.lit(None, dtype=pl.Date).alias(Vehicle.customer_delivery_date),
        )
    )

    output.write_table(result)
