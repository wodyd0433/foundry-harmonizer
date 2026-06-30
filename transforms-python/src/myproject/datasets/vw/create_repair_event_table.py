"""VW Repair Event — aggregated from VW Harmonized.

VW Harmonized 를 ``repair_event_pk`` 단위로 group_by 하여 1 event = 1 row 생성.
Cost 컬럼은 SUM 으로 집계. ``abs(tf)`` 로직 덕분에 reversal 행 (±) 이 자연스럽게
0 으로 cancel 되어 SUM 결과에 반영된다.
"""

import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ...schemas.customer import Customer
from ...schemas.repair_event import RepairEvent
from . import _constants as C


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/"
        "Datasets/Customers/VW/02. Field Action_Specific/Harmonized/VW Repair Event",
        checks=RepairEvent.checks(),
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

    aggregated = (
        C.apply_project_mapping(
            vw_harmonized.polars(lazy=True),
            module_pn_master.polars(lazy=True),
        )
        .filter(pl.col("vin").is_not_null() & pl.col("repair_date").is_not_null())
        .group_by("repair_event_pk")
        .agg(
            # 동일 repair event 안에서는 vin / repair_date / project 가 같으므로 first().
            pl.first("vin"),
            pl.first("repair_date"),
            pl.first("mileage"),
            pl.first("project").alias("_project"),
            # 청구 라인 수
            pl.len().cast(pl.Int64).alias("claim_count"),
            # Cost SUM (reversal +/- 짝은 abs(tf) 로직 덕분에 cancel 됨)
            pl.col("labor_cost_tf100").sum().alias("_labor_cost"),
            pl.col("part_cost_tf100").sum().alias("_part_cost"),
            pl.col("extra_cost_tf100").sum().alias("_extra_cost"),
            pl.col("total_cost_tf100").sum().alias("_total_cost"),
            pl.col("labor_cost").sum().alias("_labor_cost_tf"),
            pl.col("part_cost").sum().alias("_part_cost_tf"),
            pl.col("extra_cost").sum().alias("_extra_cost_tf"),
            pl.col("total_cost").sum().alias("_total_cost_tf"),
        )
    )

    result = aggregated.select(
        pl.col("repair_event_pk").alias(RepairEvent.repair_event_pk),
        pl.col("vin").alias(RepairEvent.vin),
        pl.lit(Customer.VW).alias(RepairEvent.customer_id),
        pl.lit(C.CLAIM_CATEGORY).alias(RepairEvent.claim_category),
        pl.col("_project").alias(RepairEvent.project),
        (pl.lit(Customer.VW) + pl.lit("-") + pl.col("_project")).alias(
            RepairEvent.project_pk
        ),
        pl.lit(None, dtype=pl.Date).alias(RepairEvent.received_date),
        pl.col("repair_date").alias(RepairEvent.repair_date),
        pl.col("mileage").alias(RepairEvent.mileage),
        pl.lit(C.DEFAULT_MILEAGE_TYPE).alias(RepairEvent.mileage_type),
        pl.col("claim_count").alias(RepairEvent.claim_count),
        # ─── Cost (TF=100 raw, sum across claim lines) ──────────────────────
        pl.col("_labor_cost").alias(RepairEvent.labor_cost),
        pl.col("_part_cost").alias(RepairEvent.part_cost),
        pl.col("_extra_cost").alias(RepairEvent.extra_cost),
        pl.col("_total_cost").alias(RepairEvent.total_cost),
        pl.lit(C.DEFAULT_CURRENCY).alias(RepairEvent.currency_code),
        fx.alias(RepairEvent.exchange_rate_to_usd),
        (pl.col("_labor_cost") * fx).alias(RepairEvent.labor_cost_usd),
        (pl.col("_part_cost") * fx).alias(RepairEvent.part_cost_usd),
        (pl.col("_extra_cost") * fx).alias(RepairEvent.extra_cost_usd),
        (pl.col("_total_cost") * fx).alias(RepairEvent.total_cost_usd),
        # ─── Cost (post-TF, sum across claim lines) ─────────────────────────
        pl.col("_labor_cost_tf").alias(RepairEvent.labor_cost_tf),
        pl.col("_part_cost_tf").alias(RepairEvent.part_cost_tf),
        pl.col("_extra_cost_tf").alias(RepairEvent.extra_cost_tf),
        pl.col("_total_cost_tf").alias(RepairEvent.total_cost_tf),
        (pl.col("_labor_cost_tf") * fx).alias(RepairEvent.labor_cost_usd_tf),
        (pl.col("_part_cost_tf") * fx).alias(RepairEvent.part_cost_usd_tf),
        (pl.col("_extra_cost_tf") * fx).alias(RepairEvent.extra_cost_usd_tf),
        (pl.col("_total_cost_tf") * fx).alias(RepairEvent.total_cost_usd_tf),
        # VW 원천에 청구일이 없어 합성 고정값(C.INVOICE_DATE)을 사용한다.
        # 과거 이 값이 null 이라 ClaimGuard(Repair Event Validation Summary)까지
        # invoice_date 가 전파되지 않았다. Warranty Claim / Invoice 와 동일한 단일 상수.
        pl.lit(C.INVOICE_DATE, dtype=pl.Date).alias(RepairEvent.latest_invoice_date),
        # title = "{VIN} ({repair_date})" (모든 customer 컨벤션 동일)
        (
            pl.col("vin")
            + pl.lit(" (")
            + pl.col("repair_date").cast(pl.Utf8)
            + pl.lit(")")
        ).alias(RepairEvent.title),
    ).collect()

    output_dataset.write_table(result)
