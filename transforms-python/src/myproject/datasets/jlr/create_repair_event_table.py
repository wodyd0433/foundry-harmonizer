"""JLR Repair Event — Merge Quarterly + Sample Market repair events."""
import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.customer import Customer
from ...schemas.repair_event import RepairEvent

_BASE = "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/JLR/Harmonized"


@transform.using(
    output_dataset=Output(
        f"{_BASE}/JLR Repair Event",
        checks=RepairEvent.checks(),
    ),
    qtr_enriched=Input("ri.foundry.main.dataset.c0a124bf-12f2-4694-99e8-05cb2bcc68dd"),
    sm_enriched=Input("ri.foundry.main.dataset.af7ae0e0-6642-49a7-8388-6736adedb60a"),
)
def compute(
    output_dataset: LightweightOutput,
    qtr_enriched: LightweightInput,
    sm_enriched: LightweightInput,
):
    qtr_df = qtr_enriched.polars()
    sm_df = sm_enriched.polars()

    # -----------------------------------------------------------
    # 1. Quarterly repair events
    # -----------------------------------------------------------
    qtr_claims = qtr_df.select(
        pl.col("VIN").alias("vin"),
        pl.col("repair_date").str.to_date("%Y-%m-%d", strict=False).alias("repair_date"),
        pl.col("mileage").cast(pl.Int64, strict=False).alias("mileage"),
        pl.col("mileage_type"),
        pl.col("Labor_Cost").cast(pl.Float64, strict=False).alias("labor_cost"),
        pl.col("Part_Cost").cast(pl.Float64, strict=False).alias("part_cost"),
        pl.col("Total").cast(pl.Float64, strict=False).alias("total_cost"),
        pl.lit(Customer.JLR).alias("customer_id"),
        pl.lit(None).cast(pl.Date).alias("received_date"),
        pl.lit(None).cast(pl.Utf8).alias("project"),
    ).with_columns(
        pl.concat_str([pl.col("vin"), pl.col("repair_date").cast(pl.Utf8)], separator="_").alias("repair_event_pk"),
    )

    qtr_events = qtr_claims.group_by("repair_event_pk").agg(
        pl.col("vin").first(),
        pl.col("customer_id").first(),
        pl.col("repair_date").max(),
        pl.col("received_date").first(),
        pl.col("mileage").min(),
        pl.col("mileage_type").first(),
        pl.count().cast(pl.Int64).alias("claim_count"),
        pl.col("labor_cost").sum(),
        pl.col("part_cost").sum(),
        pl.lit(0.0).first().alias("extra_cost"),
        pl.col("total_cost").sum(),
        pl.col("project").first(),
    )

    # -----------------------------------------------------------
    # 2. Sample Market repair events
    # -----------------------------------------------------------
    sm_claims = sm_df.select(
        pl.col("VIN").alias("vin"),
        pl.col("issue_repair_date").str.to_date("%Y-%m-%d", strict=False).alias("repair_date"),
        pl.col("issue_mileage").cast(pl.Int64, strict=False).alias("mileage"),
        pl.col("issue_mileage_type").alias("mileage_type"),
        pl.col("Labor_Cost").cast(pl.Float64, strict=False).alias("labor_cost"),
        pl.col("Part_Cost").cast(pl.Float64, strict=False).alias("part_cost"),
        pl.col("Total").cast(pl.Float64, strict=False).alias("total_cost"),
        pl.lit(Customer.JLR).alias("customer_id"),
        pl.lit(None).cast(pl.Date).alias("received_date"),
        pl.lit(None).cast(pl.Utf8).alias("project"),
    ).with_columns(
        pl.concat_str([pl.col("vin"), pl.col("repair_date").cast(pl.Utf8)], separator="_").alias("repair_event_pk"),
    )

    sm_events = sm_claims.group_by("repair_event_pk").agg(
        pl.col("vin").first(),
        pl.col("customer_id").first(),
        pl.col("repair_date").max(),
        pl.col("received_date").first(),
        pl.col("mileage").min(),
        pl.col("mileage_type").first(),
        pl.count().cast(pl.Int64).alias("claim_count"),
        pl.col("labor_cost").sum(),
        pl.col("part_cost").sum(),
        pl.lit(0.0).first().alias("extra_cost"),
        pl.col("total_cost").sum(),
        pl.col("project").first(),
    )

    # -----------------------------------------------------------
    # 3. Merge QTR + SM and final select
    # -----------------------------------------------------------
    result = pl.concat([qtr_events, sm_events]).select(
        pl.col("repair_event_pk").alias(RepairEvent.repair_event_pk),
        pl.col("vin").alias(RepairEvent.vin),
        pl.col("customer_id").alias(RepairEvent.customer_id),
        pl.col("repair_date").alias(RepairEvent.repair_date),
        pl.col("received_date").alias(RepairEvent.received_date),
        pl.col("mileage").alias(RepairEvent.mileage),
        pl.col("mileage_type").alias(RepairEvent.mileage_type),
        pl.col("claim_count").alias(RepairEvent.claim_count),
        pl.col("labor_cost").alias(RepairEvent.labor_cost),
        pl.col("part_cost").alias(RepairEvent.part_cost),
        pl.col("extra_cost").alias(RepairEvent.extra_cost),
        pl.col("total_cost").alias(RepairEvent.total_cost),
        pl.col("project"),
    )

    output_dataset.write_table(result)
