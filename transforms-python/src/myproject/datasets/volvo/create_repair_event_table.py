"""Volvo Repair Event — aggregated from EV + PHEV Warranty Claim Integrated (one event per VIN + repair_date).

Repair events are derived by grouping warranty claim lines by (VIN, repair_date).
Cost columns are summed across claims sharing the same repair event.
Technical factor (tf) and exchange rate are applied to derive _tf and _usd variants.
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.repair_event import RepairEvent
from ..shared import MILEAGE_TYPE_MAP
from ._union_ev_phev import union_ev_phev


def repair_event_claim_category_expr() -> pl.Expr:
    """Return Field Specific when any upstream claim is Field Specific."""
    return (
        pl.when((pl.col("claim_category") == "Field Specific").any())
        .then(pl.lit("Field Specific"))
        .otherwise(pl.lit("Field General"))
        .alias("claim_category")
    )


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.051a36d2-cfb4-4a3e-bc12-91a109054973",
        checks=RepairEvent.checks(),
    ),
    volvo_ev=Input("ri.foundry.main.dataset.d5b4aeb3-95c5-4e28-aa56-8e7e6aeb0c3e"),
    volvo_phev=Input("ri.foundry.main.dataset.2bd7cda5-ffc1-4e4e-8bf4-e7ea5e77a4cf"),
)
def compute(output_dataset: LightweightOutput, volvo_ev: LightweightInput, volvo_phev: LightweightInput):
    unified = union_ev_phev(volvo_ev, volvo_phev)

    df = (
        unified
        .filter(pl.col("vin").is_not_null() & pl.col("repair_date").is_not_null())
        .with_columns(
            pl.col("labor_cost").fill_null(0.0),
            pl.col("material_cost").fill_null(0.0).alias("part_cost"),
            (pl.col("markup_cost").fill_null(0.0) + pl.col("handling_cost").fill_null(0.0)).alias("extra_cost"),
            pl.col("total_cost_source").fill_null(0.0).alias("_total_cost"),
        )
        # Electrical Parts가 아닌 project를 우선 선택하도록 정렬
        .sort(pl.col("project") == "Electrical Parts")
    )

    # -----------------------------------------------------------
    # 1. Aggregate to repair event level (VIN + repair_date)
    # -----------------------------------------------------------
    repair_events = (
        df.group_by("vin", "repair_date", maintain_order=True)
        .agg(
            repair_event_claim_category_expr(),
            pl.first("project"),
            pl.first("mileage"),
            pl.first("mileage_type"),
            pl.first("currency").alias("currency_code"),
            pl.col("labor_cost").sum(),
            pl.col("part_cost").sum(),
            pl.col("extra_cost").sum(),
            pl.col("_total_cost").sum().alias("total_cost"),
            # Pre-computed TF costs (row-level TF 이미 적용됨)
            pl.col("labor_cost_tf").sum(),
            pl.col("material_cost_tf").sum().alias("part_cost_tf"),
            (pl.col("markup_cost_tf").fill_null(0.0) + pl.col("handling_cost_tf").fill_null(0.0)).sum().alias("extra_cost_tf"),
            pl.col("total_cost_source_tf").sum().alias("total_cost_tf"),
            pl.col("invoiceDate").max().alias("latest_invoice_date"),
            pl.len().cast(pl.Int64).alias("claim_count"),
        )
    )

    # -----------------------------------------------------------
    # 2. Final select — column order matches RepairEvent.SCHEMA
    #    Currency is already USD → exchange_rate_to_usd = 1.0
    # -----------------------------------------------------------
    exchange_rate = pl.lit(1.0)

    result = repair_events.select(
        pl.concat_str([
            pl.lit(Customer.VOLVO + "-"),
            pl.col("vin"),
            pl.lit("-"),
            pl.col("repair_date").cast(pl.Utf8),
        ]).alias(RepairEvent.repair_event_pk),
        pl.col("vin").alias(RepairEvent.vin),
        pl.lit(Customer.VOLVO).alias(RepairEvent.customer_id),
        pl.col("claim_category").alias(RepairEvent.claim_category),
        pl.col("project").alias(RepairEvent.project),
        (pl.lit(Customer.VOLVO) + pl.lit("-") + pl.col("project")).alias(RepairEvent.project_pk),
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
        exchange_rate.alias(RepairEvent.exchange_rate_to_usd),
        (pl.col("labor_cost") * exchange_rate).alias(RepairEvent.labor_cost_usd),
        (pl.col("part_cost") * exchange_rate).alias(RepairEvent.part_cost_usd),
        (pl.col("extra_cost") * exchange_rate).alias(RepairEvent.extra_cost_usd),
        (pl.col("total_cost") * exchange_rate).alias(RepairEvent.total_cost_usd),
        pl.col("labor_cost_tf").alias(RepairEvent.labor_cost_tf),
        pl.col("part_cost_tf").alias(RepairEvent.part_cost_tf),
        pl.col("extra_cost_tf").alias(RepairEvent.extra_cost_tf),
        pl.col("total_cost_tf").alias(RepairEvent.total_cost_tf),
        (pl.col("labor_cost_tf") * exchange_rate).alias(RepairEvent.labor_cost_usd_tf),
        (pl.col("part_cost_tf") * exchange_rate).alias(RepairEvent.part_cost_usd_tf),
        (pl.col("extra_cost_tf") * exchange_rate).alias(RepairEvent.extra_cost_usd_tf),
        (pl.col("total_cost_tf") * exchange_rate).alias(RepairEvent.total_cost_usd_tf),
        pl.col("latest_invoice_date").alias(RepairEvent.latest_invoice_date),
        (pl.col("vin") + pl.lit(" (") + pl.col("repair_date").cast(pl.Utf8) + pl.lit(")")).alias(RepairEvent.title),
    ).collect()

    result = result.with_columns(
        pl.col(RepairEvent.mileage_type).replace(MILEAGE_TYPE_MAP),
        pl.col("^.*cost.*$").round(2),
    )
    output_dataset.write_table(result)
