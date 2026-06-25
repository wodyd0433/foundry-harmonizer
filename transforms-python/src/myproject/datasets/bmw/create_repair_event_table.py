"""BMW Repair Event — aggregated from bmw_enriched (one event per VIN + Repair_date).

Repair events are derived by grouping warranty claim lines by (VIN, Repair_date).
Labor_Cost and extra costs are claim-level; Part_Cost is summed across lines.
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.repair_event import RepairEvent
from ..shared import MILEAGE_TYPE_MAP


def _build_repair_event(lazy_df: pl.LazyFrame) -> pl.DataFrame:
    """Shared transformation logic for BMW repair event."""
    # -----------------------------------------------------------
    # 1. Normalise to claim-level first (group by Claim_ID)
    # -----------------------------------------------------------
    claim_df = (
        lazy_df.group_by("Claim_ID")
        .agg(
            pl.first("VIN"),
            pl.first("Repair_date"),
            pl.first("Mileage"),
            pl.first("Mileage_type"),
            pl.first("_source_filename")
            .str.extract(r"-MD_(\d{4}-\d{2}-\d{2})")
            .str.to_date("%Y-%m-%d")
            .alias("invoice_date"),
            pl.first("Project"),
            pl.first("Labor_Cost"),
            pl.col("Part_Cost").sum().alias("part_cost_sum"),
            pl.first("Handling_Charge"),
            pl.first("Surcharge"),
            pl.first("currency_code"),
            pl.first("technical_factor"),
            pl.first("exchange_rate_to_usd"),
        )
        .with_columns(
            pl.col("Labor_Cost").fill_null(0.0),
            pl.col("part_cost_sum").fill_null(0.0),
            pl.col("Handling_Charge").fill_null(0.0),
            pl.col("Surcharge").fill_null(0.0),
        )
        .with_columns(
            (pl.col("Handling_Charge") + pl.col("Surcharge")).alias("extra_cost"),
        )
        .with_columns(
            (pl.col("Labor_Cost") + pl.col("part_cost_sum") + pl.col("extra_cost")).alias("total_cost"),
            (pl.col("Labor_Cost") * pl.col("technical_factor")).alias("labor_cost_tf"),
            (pl.col("part_cost_sum") * pl.col("technical_factor")).alias("part_cost_tf"),
            (pl.col("extra_cost") * pl.col("technical_factor")).alias("extra_cost_tf"),
        )
        .filter(pl.col("VIN").is_not_null() & pl.col("Repair_date").is_not_null())
        .with_columns(
            pl.concat_str(
                [pl.lit(Customer.BMW + "-"), pl.col("VIN"), pl.lit("-"), pl.col("Repair_date").cast(pl.Utf8)]
            ).alias("repair_event_pk"),
        )
    )

    # -----------------------------------------------------------
    # 2. Aggregate claim-level data to repair event level (VIN + Repair_date)
    # -----------------------------------------------------------
    repair_events = (
        claim_df.group_by("repair_event_pk")
        .agg(
            pl.first("VIN"),
            pl.first("Repair_date").alias("repair_date"),
            pl.first("Mileage").alias("mileage"),
            pl.first("Mileage_type").alias("mileage_type"),
            pl.first("Project").alias("project"),
            pl.first("currency_code"),
            pl.first("exchange_rate_to_usd"),
            pl.col("Labor_Cost").sum().alias("labor_cost"),
            pl.col("part_cost_sum").sum().alias("part_cost"),
            pl.col("extra_cost").sum().alias("extra_cost"),
            pl.col("total_cost").sum().alias("total_cost"),
            pl.col("labor_cost_tf").sum(),
            pl.col("part_cost_tf").sum(),
            pl.col("extra_cost_tf").sum(),
            pl.len().cast(pl.Int64).alias("claim_count"),
            pl.col("invoice_date").max().alias("latest_invoice_date"),
        )
        .with_columns(
            (pl.col("labor_cost_tf") + pl.col("part_cost_tf") + pl.col("extra_cost_tf")).alias("total_cost_tf"),
        )
    )

    # -----------------------------------------------------------
    # 3. Final select — column order matches RepairEvent.SCHEMA
    # -----------------------------------------------------------
    result = repair_events.select(
        pl.col("repair_event_pk").alias(RepairEvent.repair_event_pk),
        pl.col("VIN").alias(RepairEvent.vin),
        pl.lit(Customer.BMW).alias(RepairEvent.customer_id),
        pl.lit("General").alias(RepairEvent.claim_category),
        pl.col("project").alias(RepairEvent.project),
        (pl.lit(Customer.BMW) + pl.lit("-") + pl.col("project")).alias(RepairEvent.project_pk),
        pl.lit(None).cast(pl.Date).alias(RepairEvent.received_date),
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
        (pl.col("labor_cost") * pl.col("exchange_rate_to_usd")).alias(RepairEvent.labor_cost_usd),
        (pl.col("part_cost") * pl.col("exchange_rate_to_usd")).alias(RepairEvent.part_cost_usd),
        (pl.col("extra_cost") * pl.col("exchange_rate_to_usd")).alias(RepairEvent.extra_cost_usd),
        (pl.col("total_cost") * pl.col("exchange_rate_to_usd")).alias(RepairEvent.total_cost_usd),
        pl.col("labor_cost_tf").alias(RepairEvent.labor_cost_tf),
        pl.col("part_cost_tf").alias(RepairEvent.part_cost_tf),
        pl.col("extra_cost_tf").alias(RepairEvent.extra_cost_tf),
        pl.col("total_cost_tf").alias(RepairEvent.total_cost_tf),
        (pl.col("labor_cost_tf") * pl.col("exchange_rate_to_usd")).alias(RepairEvent.labor_cost_usd_tf),
        (pl.col("part_cost_tf") * pl.col("exchange_rate_to_usd")).alias(RepairEvent.part_cost_usd_tf),
        (pl.col("extra_cost_tf") * pl.col("exchange_rate_to_usd")).alias(RepairEvent.extra_cost_usd_tf),
        (pl.col("total_cost_tf") * pl.col("exchange_rate_to_usd")).alias(RepairEvent.total_cost_usd_tf),
        pl.col("latest_invoice_date").alias(RepairEvent.latest_invoice_date),
        (pl.col("VIN") + pl.lit(" (") + pl.col("repair_date").cast(pl.Utf8) + pl.lit(")")).alias(RepairEvent.title),
    ).collect()

    result = result.with_columns(pl.col(RepairEvent.mileage_type).replace(MILEAGE_TYPE_MAP))
    return result


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.08581315-eb82-4328-8243-77cbd869af18",
        checks=RepairEvent.checks(),
    ),
    bmw_enriched=Input("ri.foundry.main.dataset.81115616-22ad-45f5-8df9-a1ff06f8f330"),
)
def compute_1(output_dataset: LightweightOutput, bmw_enriched: LightweightInput):
    result = _build_repair_event(bmw_enriched.polars(lazy=True))
    output_dataset.write_table(result)


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.deaedd33-c40d-4a6f-b3e8-59cc6b178a6b",
        checks=RepairEvent.checks(),
    ),
    bmw_enriched=Input("ri.foundry.main.dataset.6994bf0f-3d35-4ecf-9900-42c257e49a01"),
)
def compute_2(output_dataset: LightweightOutput, bmw_enriched: LightweightInput):
    result = _build_repair_event(bmw_enriched.polars(lazy=True))
    output_dataset.write_table(result)
