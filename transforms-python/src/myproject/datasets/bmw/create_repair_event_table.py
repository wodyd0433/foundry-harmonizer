"""BMW Repair Event — aggregated from warranty_claim table (one event per repair_event_pk).

Pipeline dependency:
  1. claim_part_item, claim_labor_item, claim_extra_item (from bmw_enriched)
  2. warranty_claim (from bmw_enriched + item tables)
  3. repair_event (this file) — from warranty_claim
  4. master_table (from warranty_claim + vehicle)

Repair events are derived by grouping warranty claims by repair_event_pk.
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.repair_event import RepairEvent
from ..shared import MILEAGE_TYPE_MAP


def _build_repair_event(claims_df: pl.DataFrame) -> pl.DataFrame:
    """Build repair events from the warranty claim table."""
    # -----------------------------------------------------------
    # 1. Group claims by repair_event_pk
    # -----------------------------------------------------------
    repair_events = (
        claims_df.filter(pl.col("repair_event_pk").is_not_null())
        .group_by("repair_event_pk")
        .agg(
            pl.col("vin").first(),
            pl.col("customer_id").first(),
            pl.col("claim_category").first(),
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
    )

    # -----------------------------------------------------------
    # 2. Final select — column order matches RepairEvent.SCHEMA
    # -----------------------------------------------------------
    result = repair_events.select(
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

    result = result.with_columns(pl.col(RepairEvent.mileage_type).replace(MILEAGE_TYPE_MAP))
    return result


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.08581315-eb82-4328-8243-77cbd869af18",
        checks=RepairEvent.checks(),
    ),
    bmw_warranty_claim=Input("ri.foundry.main.dataset.4e06b41b-3688-4430-b6e3-8757cb3b473c"),
)
def compute_1(output_dataset: LightweightOutput, bmw_warranty_claim: LightweightInput):
    result = _build_repair_event(bmw_warranty_claim.polars())
    output_dataset.write_table(result)


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.deaedd33-c40d-4a6f-b3e8-59cc6b178a6b",
        checks=RepairEvent.checks(),
    ),
    bmw_warranty_claim=Input("ri.foundry.main.dataset.eb3e81c7-1606-44b0-bff4-bd2a848e9032"),
)
def compute_2(output_dataset: LightweightOutput, bmw_warranty_claim: LightweightInput):
    result = _build_repair_event(bmw_warranty_claim.polars())
    output_dataset.write_table(result)
