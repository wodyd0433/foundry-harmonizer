"""BMW Repair Event — aggregated from bmw_enriched (one event per VIN + Repair_date).

Repair events are derived by grouping warranty claim lines by (VIN, Repair_date).
Labor_Cost and extra costs are claim-level; Part_Cost is summed across lines.
"""
import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.repair_event import RepairEvent
from ..shared import MILEAGE_TYPE_MAP


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.490eb375-3f89-41ae-9ece-21e32f6e8b85",
        checks=RepairEvent.checks(),
    ),
    bmw_enriched=Input("ri.foundry.main.dataset.7a077fd4-08bb-47ac-8924-b0ee16085ea6"),
)
def compute(output_dataset: LightweightOutput, bmw_enriched: LightweightInput):
    # -----------------------------------------------------------
    # 1. Normalise to claim-level first (group by Claim_ID)
    # -----------------------------------------------------------
    claim_df = (
        bmw_enriched.polars(lazy=True)
        .group_by("Claim_ID")
        .agg(
            pl.first("VIN"),
            pl.first("Repair_date"),
            pl.first("Mileage"),
            pl.first("Mileage_type"),
            pl.first("Credit_note_date").alias("invoice_date"),
            pl.first("Model_code"),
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
        .filter(
            pl.col("VIN").is_not_null() & pl.col("Repair_date").is_not_null()
        )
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
        claim_df
        .group_by("repair_event_pk")
        .agg(
            pl.first("VIN"),
            pl.first("Repair_date").alias("repair_date"),
            pl.first("Mileage").alias("mileage"),
            pl.first("Mileage_type").alias("mileage_type"),
            pl.first("Model_code").alias("project"),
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

    result = result.with_columns(
        pl.col(RepairEvent.mileage_type).replace(MILEAGE_TYPE_MAP)
    )
    result = result.with_columns(pl.lit("General").alias("claim_category"))
    output_dataset.write_table(result)