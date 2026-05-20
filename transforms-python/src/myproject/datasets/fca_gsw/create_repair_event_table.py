"""
FCA GSW Repair Event — Harmonizer Stage 6
==========================================
Creates RepairEvent schema from FCA GSW Warranty Claim.

Input  : FCA GSW Warranty Claim  (ri.foundry.main.dataset.f8e3d108-...)
Output : FCA GSW Repair Event    (ri.foundry.main.dataset.bed09724-...)

Key differences from FCA DT/RU Repair Event:
  - DT/RU: Input ← FCA Warranty Claim (USD, miles)
  - GSW:   Input ← FCA GSW Warranty Claim (EUR+USD, km)
  - Logic: 완전 동일 — group_by(repair_event_pk) + aggregation

Aggregation logic (identical to FCA DT/RU):
  repair_event_pk      = group key (PK, unique)
  vin                  = first()
  customer_id          = first()   → "FCA"
  project              = first()   → "GSW"
  received_date        = min()     (null for GSW — not available in invoices)
  repair_date          = max()
  mileage              = min()     (km 단위, DT/RU는 miles)
  mileage_type         = first()   → "km"
  claim_count          = pl.len()  (동일 repair_event 내 클레임 수, 신규 열)
  labor_cost           = sum()     (EUR, pre-TF)
  part_cost            = sum()     (EUR, pre-TF)
  extra_cost           = sum()     (EUR, pre-TF)
  total_cost           = sum()     (EUR, pre-TF)
  currency_code        = mode()    → "EUR"
  exchange_rate_to_usd = mean()
  labor_cost_usd       = sum()
  part_cost_usd        = sum()
  extra_cost_usd       = sum()
  total_cost_usd       = sum()
  latest_invoice_date  = max(invoice_date)  (null 허용 - NOT CHARGEABLE 326건)

Confirmed mapping (2026-04-07, col-by-col confirmed with stakeholder):
  - 20열 전체 FCA DT/RU 패턴 동일
  - 신규 열: claim_count (pl.len())
  - 이름 변경: invoice_date → latest_invoice_date (max 적용)
"""

from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.repair_event import RepairEvent


# ---------------------------------------------------------------------------
# I/O (RID only — path 사용 금지)
# ---------------------------------------------------------------------------

@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.bed09724-1a75-4bbe-b8a4-74428d1d3cd4",
        checks=RepairEvent.checks(),
    ),
    gsw_warranty_claim=Input("ri.foundry.main.dataset.f8e3d108-d407-4ca3-8fc5-74807d552c04"),
)
def compute(
    output_dataset: LightweightOutput,
    gsw_warranty_claim: LightweightInput,
):
    claims_df = gsw_warranty_claim.polars()

    # -----------------------------------------------------------
    # 1. Group claims by repair_event_pk
    #    FCA DT/RU와 완전 동일한 집계 로직
    # -----------------------------------------------------------
    repair_events = claims_df.group_by("repair_event_pk").agg(
        pl.col("vin").first(),
        pl.col("customer_id").first(),
        pl.col("project").first(),
        pl.col("repair_date").max().alias("repair_date"),
        pl.col("received_date").min().alias("received_date"),
        pl.col("mileage").min().alias("mileage"),
        pl.col("mileage_type").first().alias("mileage_type"),
        pl.len().cast(pl.Int64).alias("claim_count"),
        pl.col("labor_cost").sum().alias("labor_cost"),
        pl.col("part_cost").sum().alias("part_cost"),
        pl.col("extra_cost").sum().alias("extra_cost"),
        pl.col("total_cost").sum().alias("total_cost"),
        pl.col("currency_code").drop_nulls().mode().first().alias("currency_code"),
        pl.col("exchange_rate_to_usd").mean().alias("exchange_rate_to_usd"),
        pl.col("labor_cost_usd").sum().alias("labor_cost_usd"),
        pl.col("part_cost_usd").sum().alias("part_cost_usd"),
        pl.col("extra_cost_usd").sum().alias("extra_cost_usd"),
        pl.col("total_cost_usd").sum().alias("total_cost_usd"),
        pl.col("labor_cost_tf").sum().alias("labor_cost_tf"),
        pl.col("part_cost_tf").sum().alias("part_cost_tf"),
        pl.col("extra_cost_tf").sum().alias("extra_cost_tf"),
        pl.col("total_cost_tf").sum().alias("total_cost_tf"),
        pl.col("labor_cost_usd_tf").sum().alias("labor_cost_usd_tf"),
        pl.col("part_cost_usd_tf").sum().alias("part_cost_usd_tf"),
        pl.col("extra_cost_usd_tf").sum().alias("extra_cost_usd_tf"),
        pl.col("total_cost_usd_tf").sum().alias("total_cost_usd_tf"),
        pl.col("invoice_date").max().alias("latest_invoice_date"),
    )

    # -----------------------------------------------------------
    # 2. Final select — RepairEvent.SCHEMA 열 순서 준수
    # -----------------------------------------------------------
    repair_events = repair_events.select(
        pl.col("repair_event_pk").alias(RepairEvent.repair_event_pk),
        pl.col("vin").alias(RepairEvent.vin),
        pl.col("customer_id").alias(RepairEvent.customer_id),
        pl.col("project").alias(RepairEvent.project),
        (pl.col("customer_id") + pl.lit("-") + pl.col("project")).alias(RepairEvent.project_pk),
        pl.col("received_date").alias(RepairEvent.received_date),
        pl.col("repair_date").alias(RepairEvent.repair_date),
        pl.col("mileage").alias(RepairEvent.mileage),
        pl.col("mileage_type").alias(RepairEvent.mileage_type),
        pl.col("claim_count").alias(RepairEvent.claim_count),
        pl.col("labor_cost").alias(RepairEvent.labor_cost),
        pl.col("part_cost").alias(RepairEvent.part_cost),
        pl.col("extra_cost").alias(RepairEvent.extra_cost),
        pl.col("total_cost").alias(RepairEvent.total_cost),
        pl.col("currency_code").alias(RepairEvent.currency_code),
        pl.col("exchange_rate_to_usd").alias(RepairEvent.exchange_rate_to_usd),
        pl.col("labor_cost_usd").alias(RepairEvent.labor_cost_usd),
        pl.col("part_cost_usd").alias(RepairEvent.part_cost_usd),
        pl.col("extra_cost_usd").alias(RepairEvent.extra_cost_usd),
        pl.col("total_cost_usd").alias(RepairEvent.total_cost_usd),
        pl.col("labor_cost_tf").alias(RepairEvent.labor_cost_tf),
        pl.col("part_cost_tf").alias(RepairEvent.part_cost_tf),
        pl.col("extra_cost_tf").alias(RepairEvent.extra_cost_tf),
        pl.col("total_cost_tf").alias(RepairEvent.total_cost_tf),
        pl.col("labor_cost_usd_tf").alias(RepairEvent.labor_cost_usd_tf),
        pl.col("part_cost_usd_tf").alias(RepairEvent.part_cost_usd_tf),
        pl.col("extra_cost_usd_tf").alias(RepairEvent.extra_cost_usd_tf),
        pl.col("total_cost_usd_tf").alias(RepairEvent.total_cost_usd_tf),
        pl.col("latest_invoice_date").alias(RepairEvent.latest_invoice_date),
    )

    repair_events = repair_events.with_columns(
        (pl.col("vin") + pl.lit(" (") + pl.col("repair_date").cast(pl.Utf8) + pl.lit(")")).alias("title")
    )

    repair_events = repair_events.with_columns(pl.lit("General").alias("claim_category"))

    output_dataset.write_table(repair_events)