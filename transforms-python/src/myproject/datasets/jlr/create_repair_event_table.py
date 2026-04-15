"""JLR Repair Event — Merge Quarterly + Sample Market repair events."""
import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.customer import Customer
from ...schemas.repair_event import RepairEvent

@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.b797cee7-b578-48cd-b947-dd758025e0e1",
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
    # 1. Quarterly claims — normalise columns
    # -----------------------------------------------------------
    qtr_claims = qtr_df.select(
        pl.col("VIN").alias("vin"),
        pl.col("repair_date").str.to_date("%Y-%m-%d", strict=False).alias("repair_date"),
        pl.col("mileage").cast(pl.Float64, strict=False).cast(pl.Int64, strict=False).alias("mileage"),
        pl.col("mileage_type"),
        pl.col("Labor_Cost").cast(pl.Float64, strict=False).alias("labor_cost"),
        pl.col("Part_Cost").cast(pl.Float64, strict=False).alias("part_cost"),
        pl.col("Total").cast(pl.Float64, strict=False).alias("total_cost"),
        pl.lit(Customer.JLR).alias("customer_id"),
        pl.lit(None).cast(pl.Date).alias("received_date"),
        pl.col("vehicle_name").str.extract(r"\(([^)]+)\)", 1).alias("project"),
        pl.col("invoice_date").str.to_date("%Y-%m-%d", strict=False).alias("invoice_date"),
        (pl.col("Labor_Cost").cast(pl.Float64, strict=False) * (pl.col("technical_factor") / 100.0)).alias("labor_cost_tf"),
        (pl.col("Part_Cost").cast(pl.Float64, strict=False) * (pl.col("technical_factor") / 100.0)).alias("part_cost_tf"),
        (pl.col("Total").cast(pl.Float64, strict=False) * (pl.col("technical_factor") / 100.0)).alias("total_cost_tf"),
    )

    # -----------------------------------------------------------
    # 2. Sample Market claims — normalise columns
    # -----------------------------------------------------------
    sm_claims = sm_df.select(
        pl.col("VIN").alias("vin"),
        pl.col("issue_repair_date").str.to_date("%Y-%m-%d", strict=False).alias("repair_date"),
        pl.col("issue_mileage").cast(pl.Float64, strict=False).cast(pl.Int64, strict=False).alias("mileage"),
        pl.col("issue_mileage_type").alias("mileage_type"),
        pl.col("Labor_Cost").cast(pl.Float64, strict=False).alias("labor_cost"),
        pl.col("Part_Cost").cast(pl.Float64, strict=False).alias("part_cost"),
        pl.col("Total").cast(pl.Float64, strict=False).alias("total_cost"),
        pl.lit(Customer.JLR).alias("customer_id"),
        pl.lit(None).cast(pl.Date).alias("received_date"),
        pl.col("issue_vehicle_name").str.extract(r"\(([^)]+)\)", 1).alias("project"),
        pl.col("issue_invoice_date").str.to_date("%Y-%m-%d", strict=False).alias("invoice_date"),
        (pl.col("Labor_Cost").cast(pl.Float64, strict=False) * (pl.col("technical_factor") / 100.0)).alias("labor_cost_tf"),
        (pl.col("Part_Cost").cast(pl.Float64, strict=False) * (pl.col("technical_factor") / 100.0)).alias("part_cost_tf"),
        (pl.col("Total").cast(pl.Float64, strict=False) * (pl.col("technical_factor") / 100.0)).alias("total_cost_tf"),
    )

    # -----------------------------------------------------------
    # 3. Concat QTR + SM, filter nulls, build PK, then aggregate
    # -----------------------------------------------------------
    all_claims = (
        pl.concat([qtr_claims, sm_claims])
        .filter(pl.col("vin").is_not_null() & pl.col("repair_date").is_not_null())
        .with_columns(
            pl.concat_str(
                [pl.col("customer_id"), pl.col("vin"), pl.col("repair_date").cast(pl.Utf8)],
                separator="-",
            ).alias("repair_event_pk"),
        )
    )

    repair_events = all_claims.group_by("repair_event_pk").agg(
        pl.col("vin").first(),
        pl.col("customer_id").first(),
        pl.col("repair_date").max(),
        pl.col("received_date").first(),
        pl.col("mileage").min(),
        pl.col("mileage_type").first(),
        pl.len().cast(pl.Int64).alias("claim_count"),
        pl.col("labor_cost").sum(),
        pl.col("part_cost").sum(),
        pl.lit(0.0).first().alias("extra_cost"),
        pl.col("total_cost").sum(),
        pl.col("labor_cost_tf").sum(),
        pl.col("part_cost_tf").sum(),
        pl.lit(0.0).first().alias("extra_cost_tf"),
        pl.col("total_cost_tf").sum(),
        pl.col("project").first(),
        pl.col("invoice_date").max().alias("latest_invoice_date"),
    )

    # -----------------------------------------------------------
    # 4. Final select — column order matches RepairEvent.SCHEMA
    # -----------------------------------------------------------
    result = repair_events.select(
        pl.col("repair_event_pk").alias(RepairEvent.repair_event_pk),
        pl.col("vin").alias(RepairEvent.vin),
        pl.col("customer_id").alias(RepairEvent.customer_id),
        pl.col("project").alias(RepairEvent.project),
        pl.col("received_date").alias(RepairEvent.received_date),
        pl.col("repair_date").alias(RepairEvent.repair_date),
        pl.col("mileage").alias(RepairEvent.mileage),
        pl.col("mileage_type").alias(RepairEvent.mileage_type),
        pl.col("claim_count").alias(RepairEvent.claim_count),
        pl.col("labor_cost").alias(RepairEvent.labor_cost),
        pl.col("part_cost").alias(RepairEvent.part_cost),
        pl.col("extra_cost").alias(RepairEvent.extra_cost),
        pl.col("total_cost").alias(RepairEvent.total_cost),
        pl.lit("GBP").cast(pl.Utf8).alias(RepairEvent.currency_code),
        pl.lit(1.30).cast(pl.Float64).alias(RepairEvent.exchange_rate_to_usd),
        (pl.col("labor_cost") * 1.30).alias(RepairEvent.labor_cost_usd),
        (pl.col("part_cost") * 1.30).alias(RepairEvent.part_cost_usd),
        (pl.col("extra_cost") * 1.30).alias(RepairEvent.extra_cost_usd),
        (pl.col("total_cost") * 1.30).alias(RepairEvent.total_cost_usd),
        pl.col("labor_cost_tf").alias(RepairEvent.labor_cost_tf),
        pl.col("part_cost_tf").alias(RepairEvent.part_cost_tf),
        pl.col("extra_cost_tf").alias(RepairEvent.extra_cost_tf),
        pl.col("total_cost_tf").alias(RepairEvent.total_cost_tf),
        (pl.col("labor_cost_tf") * 1.30).alias(RepairEvent.labor_cost_usd_tf),
        (pl.col("part_cost_tf") * 1.30).alias(RepairEvent.part_cost_usd_tf),
        (pl.col("extra_cost_tf") * 1.30).alias(RepairEvent.extra_cost_usd_tf),
        (pl.col("total_cost_tf") * 1.30).alias(RepairEvent.total_cost_usd_tf),
        pl.col("latest_invoice_date").alias(RepairEvent.latest_invoice_date),
        (pl.col("vin") + pl.lit(" (") + pl.col("repair_date").cast(pl.Utf8) + pl.lit(")")).alias(RepairEvent.title),
    )

    # Map mileage type codes to full display names for consistent display
    MILEAGE_TYPE_MAP = {"M": "Miles", "K": "Kilometer", "km": "Kilometer"}
    result = result.with_columns(
        pl.col(RepairEvent.mileage_type).replace(MILEAGE_TYPE_MAP)
    )

    output_dataset.write_table(result)
