"""VW Vehicle — one row per unique VIN.

Derived from VW Harmonized by deduplicating on VIN. Following PSA / RSA convention,
``model_year`` is derived from ``production_date.year()`` rather than the SAE J853
VIN 10th-character mapping (used by Volvo / JLR). 이유:
  - VW Harmonized 에 ``production_date`` 가 신뢰성 있게 채워져 있음.
  - SAE J853 매핑은 30년 주기로 모호함 (예: ``A`` 는 1980/2010/2040 중 어느 것인지
    추가 정보 없이 판단 불가).

VW FG (Field General) Claims Initial 의 VIN 도 합산. VW Harmonized 에 이미 존재하는
VIN 은 Harmonized 데이터를 우선하고, VW FG 에만 있는 VIN 을 추가한다.
"""

import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ...schemas.vehicle import Vehicle
from ...schemas.customer import Customer
from . import _constants as C
from .vw_fg import _constants as FG_C


@transform.using(
    # VW Vehicle
    output_dataset=Output(
        "ri.foundry.main.dataset.ba63b82a-9e7c-45ab-81f4-0106d8f36356",
        checks=Vehicle.checks(),
    ),
    # VW Harmonized
    vw_harmonized=Input(
        "ri.foundry.main.dataset.df64217a-2f97-4389-879e-0a426ed52298"
    ),
    module_pn_master=Input(C.MODULE_PN_MASTER_PATH),
    # VW Claims Initial (VW FG source)
    vw_claims_initial=Input(FG_C.VW_CLAIMS_INITIAL_RID),
)
def compute(
    output_dataset: LightweightOutput,
    vw_harmonized: LightweightInput,
    module_pn_master: LightweightInput,
    vw_claims_initial: LightweightInput,
) -> None:
    # ── 1. VW Harmonized → Vehicle (기존 로직) ────────────────────────────────
    vw_vehicles = (
        C.apply_project_mapping(
            vw_harmonized.polars(lazy=True),
            module_pn_master.polars(lazy=True),
        )
        .filter(pl.col("vin").is_not_null())
        .group_by("vin")
        .agg(
            pl.col("model").drop_nulls().first(),
            pl.col("production_date").drop_nulls().first(),
            pl.col("warranty_start_date").drop_nulls().first(),
            pl.col("project").drop_nulls().first(),
        )
        .with_columns(
            pl.col("production_date").dt.year().cast(pl.Utf8).alias("_model_year"),
        )
        .select(
            pl.col("vin").alias(Vehicle.vin),
            pl.col("_model_year").alias(Vehicle.model_year),
            pl.col("model").alias(Vehicle.model),
            pl.col("production_date").alias(Vehicle.assembly_date),
            pl.col("warranty_start_date").alias(Vehicle.warranty_start_date),
            pl.lit(None, dtype=pl.Date).alias(Vehicle.sold_date),
            pl.lit(None, dtype=pl.Date).alias(Vehicle.customer_delivery_date),
            pl.lit(Customer.VW).alias(Vehicle.customer_id),
            pl.col("project").alias(Vehicle.project),
        )
    )

    # ── 2. VW FG Claims Initial → Vehicle (FG 전용 VIN만 추가) ────────────────
    fg_df = vw_claims_initial.polars(lazy=True)
    fg_vehicles = (
        fg_df.unique()
        .filter(pl.col("vin").is_not_null() & (pl.col("vin") != ""))
        .sort("repair_date", descending=True)
        .group_by("vin")
        .first()
        .select(
            pl.col("vin").alias(Vehicle.vin),
            pl.lit(None, dtype=pl.Utf8).alias(Vehicle.model_year),
            pl.lit(None, dtype=pl.Utf8).alias(Vehicle.model),
            pl.col("production_date").alias(Vehicle.assembly_date),
            pl.col("register_install_date").alias(Vehicle.warranty_start_date),
            pl.lit(None, dtype=pl.Date).alias(Vehicle.sold_date),
            pl.lit(None, dtype=pl.Date).alias(Vehicle.customer_delivery_date),
            pl.lit(Customer.VW).alias(Vehicle.customer_id),
            pl.col("project").alias(Vehicle.project),
        )
    )

    # ── 3. 합산: VW Harmonized 우선, FG 에만 있는 VIN 추가 ───────────────────
    vw_collected = vw_vehicles.collect()
    fg_collected = fg_vehicles.collect()

    # VW Harmonized 에 이미 있는 VIN 제외
    existing_vins = vw_collected.get_column(Vehicle.vin)
    fg_only = fg_collected.filter(~pl.col(Vehicle.vin).is_in(existing_vins))

    result = pl.concat([vw_collected, fg_only], how="diagonal")
    output_dataset.write_table(result)
