"""Ford C727 — Harmonized Repair Event table.

Reuses the same RepairEvent schema and logic as the 48V pipeline,
with C727-specific input/output datasets.
"""

from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.customer import Customer
from ...schemas.repair_event import RepairEvent


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.18175668-1e57-463d-862d-690df3cd9346",
        checks=RepairEvent.checks(),
    ),
    ford_warranty_claim=Input("ri.foundry.main.dataset.f7646ec9-eaa7-4cf6-b0d7-b7c9a07b4d43"),
)
def compute(
    output_dataset: LightweightOutput,
    ford_warranty_claim: LightweightInput,
):
    claims_df = ford_warranty_claim.polars()

    # -----------------------------------------------------------
    # 1. Group claims by repair_event_pk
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
    # 2. Final select (column order must match RepairEvent.SCHEMA exactly)
    # -----------------------------------------------------------
    repair_events = repair_events.select(
        pl.col("repair_event_pk").alias(RepairEvent.repair_event_pk),
        pl.col("vin").alias(RepairEvent.vin),
        pl.col("customer_id").alias(RepairEvent.customer_id),
        pl.lit(None).cast(pl.Utf8).alias(RepairEvent.claim_category),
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
        (pl.col("vin") + pl.lit(" (") + pl.col("repair_date").cast(pl.Utf8) + pl.lit(")")).alias(RepairEvent.title),
    )

    output_dataset.write_table(repair_events)
