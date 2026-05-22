"""PSA Repair Event — aggregated from PSA Warranty Claim.

One Repair Event = one repair visit (grouped by repair_event_pk = PSA-{VIN}-{Repair_date}).

PSA is a recall campaign structure:
  - VINs do not overlap across campaigns → no cross-campaign collision on repair_event_pk.
  - In practice, claim_count = 1 per repair event (1 VIN = 1 claim per campaign).
  - If the same VIN is repaired on the same date under multiple claims, they are summed.

Input:  PSA Warranty Claim
Output: PSA Repair Event
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.repair_event import RepairEvent


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/PSA/Harmonized/PSA Repair Event",
        checks=RepairEvent.checks(),
    ),
    psa_warranty_claim=Input("ri.foundry.main.dataset.f32582a0-5dbd-4ea4-b3c3-7ff9c1481726"),
)
def compute(output_dataset: LightweightOutput, psa_warranty_claim: LightweightInput) -> None:
    claims = psa_warranty_claim.polars(lazy=True)

    # ── 집계: repair_event_pk 기준으로 claim들 묶기 ─────────────────────────
    result = (
        claims.group_by(RepairEvent.repair_event_pk)
        .agg(
            # 단일값 필드 (같은 repair_event_pk = 같은 VIN, 같은 날짜)
            pl.first("vin").alias(RepairEvent.vin),
            pl.first("customer_id").alias(RepairEvent.customer_id),
            # claim_category: 고유값 합치기 (e.g. "campaign", "campaign, rma")
            pl.col("claim_category").drop_nulls().unique().sort().str.concat(", ").alias(RepairEvent.claim_category),
            pl.first("project").alias(RepairEvent.project),
            pl.first("repair_date").alias(RepairEvent.repair_date),
            pl.min("mileage").alias(RepairEvent.mileage),       # 가장 초기 측정값
            pl.first("mileage_type").alias(RepairEvent.mileage_type),
            pl.first("currency_code").alias(RepairEvent.currency_code),
            pl.first("exchange_rate_to_usd").alias(RepairEvent.exchange_rate_to_usd),
            # 클레임 건수
            pl.len().alias(RepairEvent.claim_count),
            # 비용 합산
            pl.sum("labor_cost").alias(RepairEvent.labor_cost),
            pl.sum("part_cost").alias(RepairEvent.part_cost),
            pl.sum("extra_cost").alias(RepairEvent.extra_cost),
            pl.sum("total_cost").alias(RepairEvent.total_cost),
            pl.sum("labor_cost_usd").alias(RepairEvent.labor_cost_usd),
            pl.sum("part_cost_usd").alias(RepairEvent.part_cost_usd),
            pl.sum("extra_cost_usd").alias(RepairEvent.extra_cost_usd),
            pl.sum("total_cost_usd").alias(RepairEvent.total_cost_usd),
            pl.sum("labor_cost_tf").alias(RepairEvent.labor_cost_tf),
            pl.sum("part_cost_tf").alias(RepairEvent.part_cost_tf),
            pl.sum("extra_cost_tf").alias(RepairEvent.extra_cost_tf),
            pl.sum("total_cost_tf").alias(RepairEvent.total_cost_tf),
            pl.sum("labor_cost_usd_tf").alias(RepairEvent.labor_cost_usd_tf),
            pl.sum("part_cost_usd_tf").alias(RepairEvent.part_cost_usd_tf),
            pl.sum("extra_cost_usd_tf").alias(RepairEvent.extra_cost_usd_tf),
            pl.sum("total_cost_usd_tf").alias(RepairEvent.total_cost_usd_tf),
            # 가장 최근 invoice 날짜
            pl.max("invoice_date").alias(RepairEvent.latest_invoice_date),
        )
        # received_date: PSA 데이터에 없음
        .with_columns(
            pl.lit(None).cast(pl.Date).alias(RepairEvent.received_date),
        )
        # project_pk: "PSA-{Campaign_ID}"
        .with_columns(
            pl.concat_str([
                pl.lit(Customer.PSA + "-"),
                pl.col(RepairEvent.project),
            ]).alias(RepairEvent.project_pk),
        )
        # title: "{VIN} ({repair_date})"
        .with_columns(
            pl.concat_str([
                pl.col(RepairEvent.vin),
                pl.lit(" ("),
                pl.col(RepairEvent.repair_date).cast(pl.Utf8),
                pl.lit(")"),
            ]).alias(RepairEvent.title),
        )
        .select(RepairEvent.SCHEMA.names())
    )

    output_dataset.write_table(result.collect())
