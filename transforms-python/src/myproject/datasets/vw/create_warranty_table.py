"""VW Warranty Claim — 1 row per VW Harmonized claim line.

VW Harmonized 의 각 row 는 1 개의 claim 라인 (특정 부품/노동/기타 비용) 을 표현.
각 row 를 WarrantyClaim 스키마로 projection. line-level 자연키가 없으므로
``_constants.claim_pk_expr()`` (deterministic hash 기반) 으로 claim_pk 생성.

[Cost 컬럼 매핑]
  - schema.``*_cost`` (no suffix) = TF=100 raw   ← VW Harmonized ``*_cost_tf100``
  - schema.``*_cost_tf``           = post-TF      ← VW Harmonized ``*_cost``
  - ``*_usd*`` = 위 값 × ``DEFAULT_EXCHANGE_RATE_TO_USD`` (현재 고정 1.08)
"""

import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ...schemas.customer import Customer
from ...schemas.warranty_claim import WarrantyClaim
from . import _constants as C


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
        "Datasets/Customers/VW/02. Field Action_Specific/Harmonized/VW Warranty Claim",
        checks=WarrantyClaim.checks(),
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
    fx = pl.lit(C.DEFAULT_EXCHANGE_RATE_TO_USD)

    # IMPORTANT: PK 부여를 filter **이전** 에 수행해야 한다.
    # 각 item transform (Part / Labor / Extra) 마다 filter 조건이 다른데,
    # 같은 source row 는 모든 transform 에서 동일한 claim_pk 를 가져야 join 키로
    # 작동한다.
    # apply_project_mapping 은 add_pk_columns 후 호출 — 모든 item transform 에서
    # 동일하게 drop 되어 PK 일관성 유지.
    result = (
        C.apply_project_mapping(
            C.add_pk_columns(vw_harmonized.polars(lazy=True)),
            module_pn_master.polars(lazy=True),
        )
        .filter(pl.col("vin").is_not_null() & pl.col("repair_date").is_not_null())
        .with_columns(C.claim_pk_expr().alias("_claim_pk"))
        .select(
            pl.col("_claim_pk").alias(WarrantyClaim.claim_pk),
            pl.col("claim_key").alias(WarrantyClaim.claim_id),
            pl.col("vin").alias(WarrantyClaim.vin),
            pl.lit(Customer.VW).alias(WarrantyClaim.customer_id),
            pl.lit(C.CLAIM_CATEGORY).alias(WarrantyClaim.claim_category),
            pl.col("repair_event_pk").alias(WarrantyClaim.repair_event_pk),
            pl.col("mileage").alias(WarrantyClaim.mileage),
            pl.lit(C.DEFAULT_MILEAGE_TYPE).alias(WarrantyClaim.mileage_type),
            pl.col("repair_date").alias(WarrantyClaim.repair_date),
            # VW raw 에는 별도의 발생일 / 접수일 컬럼이 없음.
            pl.lit(None, dtype=pl.Date).alias(WarrantyClaim.occurrence_date),
            pl.lit(None, dtype=pl.Date).alias(WarrantyClaim.received_date),
            pl.col("country_code").alias(WarrantyClaim.country),
            # PSA 패턴: country == market (별도 market 분류가 없음).
            pl.col("country_code").alias(WarrantyClaim.market),
            # invoice_id / invoice_date 는 향후 VW Downloader 보강 (raw 에는 존재).
            pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.invoice_id),
            pl.lit(None, dtype=pl.Date).alias(WarrantyClaim.invoice_date),
            pl.col("project").alias(WarrantyClaim.project),
            # ─── Cost (TF=100 raw) ───────────────────────────────────────────
            pl.col("labor_cost_tf100").alias(WarrantyClaim.labor_cost),
            pl.col("part_cost_tf100").alias(WarrantyClaim.part_cost),
            pl.col("extra_cost_tf100").alias(WarrantyClaim.extra_cost),
            pl.col("total_cost_tf100").alias(WarrantyClaim.total_cost),
            pl.lit(C.DEFAULT_CURRENCY).alias(WarrantyClaim.currency_code),
            fx.alias(WarrantyClaim.exchange_rate_to_usd),
            (pl.col("labor_cost_tf100") * fx).alias(WarrantyClaim.labor_cost_usd),
            (pl.col("part_cost_tf100") * fx).alias(WarrantyClaim.part_cost_usd),
            (pl.col("extra_cost_tf100") * fx).alias(WarrantyClaim.extra_cost_usd),
            (pl.col("total_cost_tf100") * fx).alias(WarrantyClaim.total_cost_usd),
            # ─── Cost (post-TF, 실제 청구액) ─────────────────────────────────
            pl.col("labor_cost").alias(WarrantyClaim.labor_cost_tf),
            pl.col("part_cost").alias(WarrantyClaim.part_cost_tf),
            pl.col("extra_cost").alias(WarrantyClaim.extra_cost_tf),
            pl.col("total_cost").alias(WarrantyClaim.total_cost_tf),
            (pl.col("labor_cost") * fx).alias(WarrantyClaim.labor_cost_usd_tf),
            (pl.col("part_cost") * fx).alias(WarrantyClaim.part_cost_usd_tf),
            (pl.col("extra_cost") * fx).alias(WarrantyClaim.extra_cost_usd_tf),
            (pl.col("total_cost") * fx).alias(WarrantyClaim.total_cost_usd_tf),
            # VW raw 데이터에는 모듈 serial number / DTC / VOC / 시·도 정보 없음.
            pl.lit(None, dtype=pl.List(pl.Utf8)).alias(WarrantyClaim.serial_number),
            pl.lit(None, dtype=pl.List(pl.Utf8)).alias(WarrantyClaim.dtc),
            pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.voc),
            pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.city),
            pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.state),
            pl.lit(None, dtype=pl.Utf8).alias(WarrantyClaim.invoice_filename),
        )
        .collect()
    )

    output_dataset.write_table(result)
