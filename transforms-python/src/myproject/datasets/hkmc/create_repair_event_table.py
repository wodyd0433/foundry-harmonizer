"""HKMC Repair Event harmonization.

Aggregates HKMC Warranty Claims by repair_event_pk to produce
the common RepairEvent schema.

NOTE: Cost columns exclude negative (refund) amounts so that
refund claims (WR/CR) do not cancel out the original charges.
A threshold of 0.1 is applied to eliminate floating-point residuals.
"""
from transforms.api import transform, Input, Output, LightweightInput, LightweightOutput
import polars as pl

from ...schemas.repair_event import RepairEvent

# All cost columns that should exclude negatives
_COST_COLUMNS = [
    "labor_cost",
    "part_cost",
    "extra_cost",
    "total_cost",
    "labor_cost_usd",
    "part_cost_usd",
    "extra_cost_usd",
    "total_cost_usd",
    "labor_cost_tf",
    "part_cost_tf",
    "extra_cost_tf",
    "total_cost_tf",
    "labor_cost_usd_tf",
    "part_cost_usd_tf",
    "extra_cost_usd_tf",
    "total_cost_usd_tf",
]

# Threshold below which cost values are set to 0 (eliminates floating-point residuals)
_COST_THRESHOLD = 0.1


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.e3867dcf-e2fc-4e16-9d05-820d4ef6ce47",
        checks=RepairEvent.checks(),
    ),
    hkmc_warranty_claim=Input("ri.foundry.main.dataset.99a4936b-9c88-4a72-9b95-9b55a36303b9"),
)
def compute(
    output_dataset: LightweightOutput,
    hkmc_warranty_claim: LightweightInput,
):
    claims_df = hkmc_warranty_claim.polars()

    # Group claims by repair_event_pk
    # Cost columns: sum only non-negative values (exclude refunds WR/CR)
    repair_events = claims_df.group_by("repair_event_pk").agg(
        pl.col("vin").first(),
        pl.col("customer_id").first(),
        pl.col("claim_category").first(),
        pl.col("project").first(),
        pl.col("repair_date").max().alias("repair_date"),
        pl.col("received_date").min().alias("received_date"),
        pl.col("mileage").min().alias("mileage"),
        pl.col("mileage_type").first().alias("mileage_type"),
        pl.len().cast(pl.Int64).alias("claim_count"),
        # Cost columns: exclude negative (refund) amounts
        *[
            pl.col(col).filter(pl.col(col) >= 0).sum().alias(col)
            for col in _COST_COLUMNS
        ],
        pl.col("currency_code").drop_nulls().mode().first().alias("currency_code"),
        pl.col("exchange_rate_to_usd").mean().alias("exchange_rate_to_usd"),
        pl.col("invoice_date").max().alias("latest_invoice_date"),
    )

    # Apply threshold: values < 0.1 are set to 0 (floating-point residual cleanup)
    repair_events = repair_events.with_columns([
        pl.when(pl.col(col).abs() < _COST_THRESHOLD)
        .then(0.0)
        .otherwise(pl.col(col))
        .alias(col)
        for col in _COST_COLUMNS
    ])

    # Final select + title
    repair_events = repair_events.select(
        pl.col("repair_event_pk").alias(RepairEvent.repair_event_pk),
        pl.col("vin").alias(RepairEvent.vin),
        pl.col("customer_id").alias(RepairEvent.customer_id),
        pl.col("claim_category").alias(RepairEvent.claim_category),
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
