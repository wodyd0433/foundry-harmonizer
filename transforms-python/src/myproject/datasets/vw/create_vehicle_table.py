"""VW Vehicle — one row per unique VIN (VW 그룹: FA + VW FG + AUDI FG 통합).

세 개 VW 그룹 스트림의 차량을 VIN 기준으로 통합한다.
  1. VW Harmonized (Field Specific)         — 우선순위 0 (일반 컬럼)
  2. VW Claims Initial (VW Field General)   — 우선순위 1
  3. AUDI FG Vehicle (AUDI Field General)   — 우선순위 2

일반 컬럼은 위 우선순위로 keep-first. 단 **Model / Model_Year 는 AUDI FG 최우선**
coalesce(AUDI FG 는 두 컬럼 100% 채워진 신뢰 소스).

Phase 2: ``customer_id = VW_{brand}`` (VW_VW/VW_AUDI/VW_SKODA/VW_SEAT).
  - FA: VW Harmonized 의 customer_id(= VW_{brand}) 승계.
  - AUDI FG: 소스가 이미 VW_AUDI → 그대로 승계.
  - VW FG: Claims Initial 의 project 접미사(_VW/_SKODA/_SEAT/_AUDI)에서 brand 추출.
``project`` 는 접미사 없는 클린값(FG 는 clean_project_expr 로 정리; MEB_VW_USA 등 3-part
는 별도 담당자가 정리 예정).

다른 제조사(BMW/FCA/…/Volvo)는 이 transform 과 무관. VW 그룹 VIN dedup 은 여기서
종료하고, 전-OEM ``merge/merge_vehicle`` 은 단순 concat 유지(다른 제조사 미변경).
"""

import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ...schemas.vehicle import Vehicle
from . import _constants as C
from .vw_fg import _constants as FG_C
from .field_action import _constants as FA_C

# VIN 10번째 문자 → Model Year 매핑 (ISO 3779 표준)
VIN_YEAR_MAP = {
    "A": "2010", "B": "2011", "C": "2012", "D": "2013", "E": "2014",
    "F": "2015", "G": "2016", "H": "2017", "J": "2018", "K": "2019",
    "L": "2020", "M": "2021", "N": "2022", "P": "2023", "R": "2024",
    "S": "2025", "T": "2026", "V": "2027", "W": "2028", "X": "2029",
    "Y": "2030", "1": "2001", "2": "2002", "3": "2003", "4": "2004",
    "5": "2005", "6": "2006", "7": "2007", "8": "2008", "9": "2009",
}

# AUDI FG Vehicle (audi_general/create_vehicle_table.py 출력). 이미 Vehicle 스키마 · 1행/VIN.


@transform.using(
    # VW Vehicle
    output_dataset=Output(
        "ri.foundry.main.dataset.ba63b82a-9e7c-45ab-81f4-0106d8f36356",
        checks=Vehicle.checks(),
    ),
    # VW Harmonized (Field Specific)
    vw_harmonized=Input(
        "ri.foundry.main.dataset.df64217a-2f97-4389-879e-0a426ed52298"
    ),
    module_pn_master=Input("ri.foundry.main.dataset.73164a57-a637-44e7-ba0c-8f1b7d63fad5"),
    # VW Claims Initial (VW FG source)
    vw_claims_initial=Input("ri.foundry.main.dataset.fb1b45e7-34ef-46ea-929b-1cae7f35d63d"),
    # AUDI FG Vehicle (AUDI Field General)
    audi_fg_vehicle=Input("ri.foundry.main.dataset.eb4ddd57-6692-4cfb-9ae4-3ade58c6d589"),
    # VW FA Harmonized (Field Action) — VW 그룹 VIN 통합에 추가 (Vehicle PK=VIN, 카테고리 무관;
    # merge_vehicle 은 dedup 안 하므로 중복 VIN 방지를 위해 여기서 keep-first 통합)
    vw_fa_harmonized=Input("ri.foundry.main.dataset.0f8ade2a-344f-4c7d-bea2-90146830148d"),
)
def compute(
    output_dataset: LightweightOutput,
    vw_harmonized: LightweightInput,
    module_pn_master: LightweightInput,
    vw_claims_initial: LightweightInput,
    audi_fg_vehicle: LightweightInput,
    vw_fa_harmonized: LightweightInput,
) -> None:
    # ── 1. VW Harmonized (FA) → Vehicle [우선순위 0] ──────────────────────────
    # VW Harmonized 는 Phase 2 에서 customer_id(VW_{brand}) 컬럼을 갖는다.
    vw_vehicles = (
        C.apply_project_mapping(
            vw_harmonized.polars(lazy=True),
            module_pn_master.polars(lazy=True),
        )
        .filter(pl.col("vin").is_not_null())
        .group_by("vin")
        .agg(
            pl.col("customer_id").drop_nulls().first(),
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
            pl.col("customer_id").alias(Vehicle.customer_id),
            pl.col("project").alias(Vehicle.project),
        )
        .collect()
    )

    # ── 2. VW FG Claims Initial → Vehicle [우선순위 1] ────────────────────────
    # customer_id 는 project 접미사에서 brand 추출(VW_{brand}); project 는 클린.
    fg_vehicles = (
        vw_claims_initial.polars(lazy=True)
        .unique()
        .filter(pl.col("vin").is_not_null() & (pl.col("vin") != ""))
        .sort("repair_date", descending=True)
        .group_by("vin")
        .first()
        .select(
            pl.col("vin").alias(Vehicle.vin),
            pl.col("vin").str.slice(9, 1).replace_strict(VIN_YEAR_MAP, default=None).alias(Vehicle.model_year),
            pl.col("sales_model").alias(Vehicle.model),
            pl.col("production_date").alias(Vehicle.assembly_date),
            pl.col("register_install_date").alias(Vehicle.warranty_start_date),
            pl.lit(None, dtype=pl.Date).alias(Vehicle.sold_date),
            pl.lit(None, dtype=pl.Date).alias(Vehicle.customer_delivery_date),
            FG_C.customer_id_expr().alias(Vehicle.customer_id),
            pl.col("project").alias(Vehicle.project),
        )
        .collect()
    )

    # ── 3. AUDI FG Vehicle → Vehicle [우선순위 2; Model/Model_Year 최우선] ─────
    # 이미 Vehicle 스키마(1행/VIN) + customer_id=VW_AUDI + 클린 project.
    audi_fg_vehicles = (
        audi_fg_vehicle.polars(lazy=True)
        .filter(pl.col("vin").is_not_null() & (pl.col("vin") != ""))
        .select(
            pl.col("vin").alias(Vehicle.vin),
            pl.col("model_year").alias(Vehicle.model_year),
            pl.col("model").alias(Vehicle.model),
            pl.col("assembly_date").alias(Vehicle.assembly_date),
            pl.col("warranty_start_date").alias(Vehicle.warranty_start_date),
            pl.col("sold_date").alias(Vehicle.sold_date),
            pl.col("customer_delivery_date").alias(Vehicle.customer_delivery_date),
            pl.col("customer_id").alias(Vehicle.customer_id),
            pl.col("project").alias(Vehicle.project),
        )
        .unique(subset=[Vehicle.vin], keep="first")
        .collect()
    )

    # ── 3b. VW FA Harmonized (Field Action) → Vehicle [최후 우선순위: 신규 VIN 보강] ──
    # Vehicle PK=VIN 은 카테고리 무관(FA/FS/FG 공유)이므로, 기존 VW 그룹 통합에 FA 를
    # 최후 우선순위로 추가해 keep-first dedup(기존 VIN 은 그대로, FA-only 신규 VIN 만 보강).
    fa_vehicles = (
        FA_C.apply_project_mapping(
            vw_fa_harmonized.polars(lazy=True),
            module_pn_master.polars(lazy=True),
        )
        .filter(pl.col("vin").is_not_null())
        .group_by("vin")
        .agg(
            pl.col("customer_id").drop_nulls().first(),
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
            pl.col("customer_id").alias(Vehicle.customer_id),
            pl.col("project").alias(Vehicle.project),
        )
        .collect()
    )

    # ── 4. 일반 컬럼: VIN 기준 keep-first (우선순위 VW FS > VW FG > AUDI FG > VW FA) ──────
    base = pl.concat(
        [vw_vehicles, fg_vehicles, audi_fg_vehicles, fa_vehicles], how="diagonal"
    ).unique(subset=[Vehicle.vin], keep="first", maintain_order=True)

    # ── 5. Model / Model_Year 는 AUDI FG 소스 최우선 (요청사항) ───────────────
    audi_model = audi_fg_vehicles.select(
        pl.col(Vehicle.vin),
        pl.col(Vehicle.model).alias("_audi_model"),
        pl.col(Vehicle.model_year).alias("_audi_model_year"),
    )
    result = (
        base.join(audi_model, on=Vehicle.vin, how="left")
        .with_columns(
            pl.coalesce(pl.col("_audi_model"), pl.col(Vehicle.model)).alias(Vehicle.model),
            pl.coalesce(pl.col("_audi_model_year"), pl.col(Vehicle.model_year)).alias(
                Vehicle.model_year
            ),
        )
        .drop("_audi_model", "_audi_model_year")
        .select(Vehicle.SCHEMA.names())
        .cast(Vehicle.SCHEMA)
    )
    output_dataset.write_table(result)
