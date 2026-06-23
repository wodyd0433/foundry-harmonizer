"""Volvo Warranty Claim — from EV + PHEV Warranty Claim Integrated.

Multiple rows per claim represent different modules replaced.
Group by (vin, claim_number, period) to aggregate:
  - serial_number: flatten into single list
  - cost columns: sum
  - quantity: sum
  - other columns: first()
Currency is USD → exchange_rate_to_usd = 1.0.
"""

import json
import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.warranty_claim import WarrantyClaim
from ..shared import MILEAGE_TYPE_MAP
from ._union_ev_phev import union_ev_phev


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.083dea00-52a5-42a4-81b3-090dca391efd",
        checks=WarrantyClaim.checks(),
    ),
    volvo_ev=Input("ri.foundry.main.dataset.d5b4aeb3-95c5-4e28-aa56-8e7e6aeb0c3e"),
    volvo_phev=Input("ri.foundry.main.dataset.2bd7cda5-ffc1-4e4e-8bf4-e7ea5e77a4cf"),
)
def compute(output_dataset: LightweightOutput, volvo_ev: LightweightInput, volvo_phev: LightweightInput):
    exchange_rate = pl.lit(1.0)

    unified = union_ev_phev(volvo_ev, volvo_phev)

    # 1. Group by vin + claim_number + period (each row = 1 module)
    df = (
        unified
        .group_by("vin", "claim_number", "period")
        .agg(
            pl.first("repair_date"),
            pl.first("mileage"),
            pl.first("mileage_type"),
            pl.first("country"),
            pl.first("market"),
            pl.first("document_number"),
            pl.first("invoiceDate"),
            pl.first("project"),
            pl.first("currency"),
            pl.first("tf").fill_null(1.0).alias("technical_factor"),
            pl.first("filename_invoice"),
            pl.first("voc_summary"),
            pl.first("dtc_llm"),
            # Sum costs (each row = per-module cost)
            pl.col("labor_cost").sum(),
            pl.col("material_cost").sum().alias("part_cost"),
            (pl.col("markup_cost").fill_null(0.0) + pl.col("handling_cost").fill_null(0.0)).sum().alias("extra_cost"),
            pl.col("total_cost").sum(),
            # Flatten arrays (append all serial_numbers into one list)
            pl.col("serial_number").flatten().alias("serial_number_agg"),
        )
    )

    # 2. Compute TF and derived costs
    df = df.with_columns(
        (pl.col("labor_cost") * pl.col("technical_factor")).alias("labor_cost_tf"),
        (pl.col("part_cost") * pl.col("technical_factor")).alias("part_cost_tf"),
        (pl.col("extra_cost") * pl.col("technical_factor")).alias("extra_cost_tf"),
        # repair_event_pk
        pl.when(pl.col("repair_date").is_not_null())
        .then(pl.concat_str([
            pl.lit(Customer.VOLVO + "-"), pl.col("vin"), pl.lit("-"), pl.col("repair_date").cast(pl.Utf8),
        ]))
        .otherwise(None)
        .alias(WarrantyClaim.repair_event_pk),
        # dtc: parse dtc_llm JSON
        pl.col("dtc_llm")
        .map_elements(
            lambda s: json.loads(s) if s and s != "[]" else None,
            return_dtype=pl.List(pl.Utf8),
        )
        .alias("dtc_parsed"),
        # serial_number: drop nulls, set empty list to null
        pl.when(pl.col("serial_number_agg").list.len() > 0)
        .then(pl.col("serial_number_agg").list.drop_nulls())
        .otherwise(pl.lit(None, dtype=pl.List(pl.Utf8)))
        .alias("serial_number_final"),
    )

    # 3. Final select
    result = df.select(
        pl.concat_str([
            pl.lit(Customer.VOLVO + "-"), pl.col("vin"), pl.lit("-"),
            pl.col("claim_number"), pl.lit("-"), pl.col("period"),
        ]).alias(WarrantyClaim.claim_pk),
        pl.col("claim_number").alias(WarrantyClaim.claim_id),
        pl.col("vin").alias(WarrantyClaim.vin),
        pl.lit(Customer.VOLVO).alias(WarrantyClaim.customer_id),
        pl.lit("General").alias(WarrantyClaim.claim_category),
        pl.col(WarrantyClaim.repair_event_pk),
        pl.col("mileage").alias(WarrantyClaim.mileage),
        pl.col("mileage_type").alias(WarrantyClaim.mileage_type),
        pl.col("repair_date").alias(WarrantyClaim.repair_date),
        pl.lit(None).cast(pl.Date).alias(WarrantyClaim.occurrence_date),
        pl.lit(None).cast(pl.Date).alias(WarrantyClaim.received_date),
        pl.col("country").alias(WarrantyClaim.country),
        pl.col("market").alias(WarrantyClaim.market),
        pl.col("document_number").alias(WarrantyClaim.invoice_id),
        pl.col("invoiceDate").alias(WarrantyClaim.invoice_date),
        pl.col("project").alias(WarrantyClaim.project),
        pl.col("labor_cost").alias(WarrantyClaim.labor_cost),
        pl.col("part_cost").alias(WarrantyClaim.part_cost),
        pl.col("extra_cost").alias(WarrantyClaim.extra_cost),
        pl.col("total_cost").alias(WarrantyClaim.total_cost),
        pl.col("currency").alias(WarrantyClaim.currency_code),
        exchange_rate.alias(WarrantyClaim.exchange_rate_to_usd),
        (pl.col("labor_cost") * exchange_rate).alias(WarrantyClaim.labor_cost_usd),
        (pl.col("part_cost") * exchange_rate).alias(WarrantyClaim.part_cost_usd),
        (pl.col("extra_cost") * exchange_rate).alias(WarrantyClaim.extra_cost_usd),
        (pl.col("total_cost") * exchange_rate).alias(WarrantyClaim.total_cost_usd),
        pl.col("labor_cost_tf").alias(WarrantyClaim.labor_cost_tf),
        pl.col("part_cost_tf").alias(WarrantyClaim.part_cost_tf),
        pl.col("extra_cost_tf").alias(WarrantyClaim.extra_cost_tf),
        (pl.col("labor_cost_tf") + pl.col("part_cost_tf") + pl.col("extra_cost_tf")).alias(WarrantyClaim.total_cost_tf),
        (pl.col("labor_cost_tf") * exchange_rate).alias(WarrantyClaim.labor_cost_usd_tf),
        (pl.col("part_cost_tf") * exchange_rate).alias(WarrantyClaim.part_cost_usd_tf),
        (pl.col("extra_cost_tf") * exchange_rate).alias(WarrantyClaim.extra_cost_usd_tf),
        ((pl.col("labor_cost_tf") + pl.col("part_cost_tf") + pl.col("extra_cost_tf")) * exchange_rate).alias(WarrantyClaim.total_cost_usd_tf),
        pl.col("serial_number_final").alias(WarrantyClaim.serial_number),
        pl.col("dtc_parsed").alias(WarrantyClaim.dtc),
        pl.col("voc_summary").alias(WarrantyClaim.voc),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.city),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.state),
        pl.col("filename_invoice").alias(WarrantyClaim.invoice_filename),
    ).collect()

    result = result.with_columns(pl.col(WarrantyClaim.mileage_type).replace(MILEAGE_TYPE_MAP))
    output_dataset.write_table(result)
