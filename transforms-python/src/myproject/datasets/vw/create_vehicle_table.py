"""VW Vehicle — one row per unique VIN.

Derived from VW Harmonized by deduplicating on VIN. Following PSA / RSA convention,
``model_year`` is derived from ``production_date.year()`` rather than the SAE J853
VIN 10th-character mapping (used by Volvo / JLR). 이유:
  - VW Harmonized 에 ``production_date`` 가 신뢰성 있게 채워져 있음.
  - SAE J853 매핑은 30년 주기로 모호함 (예: ``A`` 는 1980/2010/2040 중 어느 것인지
    추가 정보 없이 판단 불가).
"""

import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ...schemas.vehicle import Vehicle
from ...schemas.customer import Customer
from . import _constants as C


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
        "Datasets/Customers/VW/02. Field Action_Specific/Harmonized/VW Vehicle",
        checks=Vehicle.checks(),
    ),
    vw_harmonized=Input(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
        "Datasets/Customers/VW/02. Field Action_Specific/Harmonized/VW Harmonized"
    ),
    module_pn_master=Input(C.MODULE_PN_MASTER_PATH),
)
def compute(
    output_dataset: LightweightOutput,
    vw_harmonized: LightweightInput,
    module_pn_master: LightweightInput,
) -> None:
    # apply_project_mapping: master 에 매칭되는 module PN 을 가진 repair_event 는
    # 해당 PJT 부여, 매칭 안된 event 는 Invalid_VW 로 분류 (drop 하지 않음).
    # → Vehicle 에 모든 VIN 보존.
    result = (
        C.apply_project_mapping(
            vw_harmonized.polars(lazy=True),
            module_pn_master.polars(lazy=True),
        )
        .filter(pl.col("vin").is_not_null())
        # 1 row per VIN. drop_nulls().first() : null 이 아닌 첫 값 우선 (PSA 패턴).
        .group_by("vin")
        .agg(
            pl.col("model").drop_nulls().first(),
            pl.col("production_date").drop_nulls().first(),
            pl.col("warranty_start_date").drop_nulls().first(),
            pl.col("project").drop_nulls().first(),
        )
        # production_date 의 year 로부터 model_year 도출 (PSA / RSA 패턴).
        .with_columns(
            pl.col("production_date").dt.year().cast(pl.Utf8).alias("_model_year"),
        )
        .select(
            pl.col("vin").alias(Vehicle.vin),
            pl.col("_model_year").alias(Vehicle.model_year),
            pl.col("model").alias(Vehicle.model),
            pl.col("production_date").alias(Vehicle.assembly_date),
            pl.col("warranty_start_date").alias(Vehicle.warranty_start_date),
            # VW raw 데이터에는 별도의 sold_date / customer_delivery_date 컬럼 없음.
            pl.lit(None, dtype=pl.Date).alias(Vehicle.sold_date),
            pl.lit(None, dtype=pl.Date).alias(Vehicle.customer_delivery_date),
            pl.lit(Customer.VW).alias(Vehicle.customer_id),
            pl.col("project").alias(Vehicle.project),
        )
        .collect()
    )
    output_dataset.write_table(result)
