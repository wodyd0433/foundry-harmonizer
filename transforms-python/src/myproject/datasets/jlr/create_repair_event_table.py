"""JLR Repair Event — Merge Quarterly + Sample Market repair events."""
import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.customer import Customer
from ...schemas.repair_event import RepairEvent

# Quarterly extra cost columns
_QTR_EXTRA_COLS = [
    "Logistic", "Landing", "Handling", "Sundry",
    "Market_Specific_VAT", "Associate", "Mark_up",
]
# Sample Market extra cost columns
_SM_EXTRA_COLS = ["Handling", "Miscellaneous"]


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/JLR/Harmonized/JLR Repair Event",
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
    # -----------------------------------------------------------
    # 1. Quarterly repair events
    # -----------------------------------------------------------
    qtr_extra_sum = sum(
        pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0) for c in _QTR_EXTRA_COLS
    )

    qtr_claim_level = (
        qtr_enriched.polars(lazy=True)
        .with_columns(
            pl.col("Labor_Cost").cast(pl.Float64, strict=False),
            pl.col("Part_Cost").cast(pl.Float64, strict=False),
            pl.col("Total").cast(pl.Float64, strict=False),
            pl.col("mileage").cast(pl.Float64, strict=False).cast(pl.Int64, strict=False),
            *[pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0) for c in _QTR_EXTRA_COLS],
        )
        .group_by("Claim_ID")
        .agg(
            pl.first("VIN"),
            pl.first("repair_date"),
            pl.first("mileage"),
            pl.first("mileage_type"),
            pl.first("Labor_Cost").alias("labor_cost"),
            pl.col("Part_Cost").sum().alias("part_cost"),
            (qtr_extra_sum).first().alias("extra_cost"),
            pl.first("Total").alias("total_cost"),
        )
    )

    qtr_events = (
        qtr_claim_level
        .filter(pl.col("repair_date").is_not_null())
        .group_by("VIN", "repair_date")
        .agg(
            pl.col("Claim_ID").n_unique().alias("claim_count"),
            pl.first("mileage"),
            pl.first("mileage_type"),
            pl.col("labor_cost").sum(),
            pl.col("part_cost").sum(),
            pl.col("extra_cost").sum(),
            pl.col("total_cost").sum(),
        )
        .with_columns(
            pl.col("repair_date").str.to_date("%Y-%m-%d", strict=False).alias("repair_date_parsed"),
            pl.concat_str([pl.col("VIN"), pl.lit("_"), pl.col("repair_date")]).alias(RepairEvent.repair_event_pk),
        )
        .select(
            pl.col(RepairEvent.repair_event_pk),
            pl.col("VIN").alias(RepairEvent.vin),
            pl.lit(Customer.JLR).alias(RepairEvent.customer_id),
            pl.lit(None).cast(pl.Date).alias(RepairEvent.received_date),
            pl.col("repair_date_parsed").alias(RepairEvent.repair_date),
            pl.col("mileage").alias(RepairEvent.mileage),
            pl.col("mileage_type").alias(RepairEvent.mileage_type),
            pl.col("claim_count").alias(RepairEvent.claim_count),
            pl.col("labor_cost").alias(RepairEvent.labor_cost),
            pl.col("part_cost").alias(RepairEvent.part_cost),
            pl.col("extra_cost").alias(RepairEvent.extra_cost),
            pl.col("total_cost").alias(RepairEvent.total_cost),
        )
    )

    # -----------------------------------------------------------
    # 2. Sample Market repair events
    # -----------------------------------------------------------
    sm_extra_sum = sum(
        pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0) for c in _SM_EXTRA_COLS
    )

    sm_events = (
        sm_enriched.polars(lazy=True)
        .with_columns(
            pl.col("Labor_Cost").cast(pl.Float64, strict=False),
            pl.col("Part_Cost").cast(pl.Float64, strict=False),
            pl.col("Total").cast(pl.Float64, strict=False),
            pl.col("issue_mileage").cast(pl.Float64, strict=False).cast(pl.Int64, strict=False),
            *[pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0) for c in _SM_EXTRA_COLS],
        )
        .filter(pl.col("issue_repair_date").is_not_null())
        .group_by("VIN", "issue_repair_date")
        .agg(
            pl.col("Wr_Label").n_unique().alias("claim_count"),
            pl.first("issue_mileage").alias("mileage"),
            pl.first("issue_mileage_type").alias("mileage_type"),
            pl.col("Labor_Cost").sum().alias("labor_cost"),
            pl.col("Part_Cost").sum().alias("part_cost"),
            (sm_extra_sum).sum().alias("extra_cost"),
            pl.col("Total").sum().alias("total_cost"),
        )
        .with_columns(
            pl.col("issue_repair_date").str.to_date("%Y-%m-%d", strict=False).alias("repair_date_parsed"),
            pl.concat_str([pl.col("VIN"), pl.lit("_"), pl.col("issue_repair_date")]).alias(RepairEvent.repair_event_pk),
        )
        .select(
            pl.col(RepairEvent.repair_event_pk),
            pl.col("VIN").alias(RepairEvent.vin),
            pl.lit(Customer.JLR).alias(RepairEvent.customer_id),
            pl.lit(None).cast(pl.Date).alias(RepairEvent.received_date),
            pl.col("repair_date_parsed").alias(RepairEvent.repair_date),
            pl.col("mileage").alias(RepairEvent.mileage),
            pl.col("mileage_type").alias(RepairEvent.mileage_type),
            pl.col("claim_count").alias(RepairEvent.claim_count),
            pl.col("labor_cost").alias(RepairEvent.labor_cost),
            pl.col("part_cost").alias(RepairEvent.part_cost),
            pl.col("extra_cost").alias(RepairEvent.extra_cost),
            pl.col("total_cost").alias(RepairEvent.total_cost),
        )
    )

    # -----------------------------------------------------------
    # 3. Merge QTR + SM
    # -----------------------------------------------------------
    result = pl.concat([qtr_events.collect(), sm_events.collect()])
    output_dataset.write_table(result)
