"""Volvo Warranty Claim — from EV + PHEV Warranty Claim Integrated.

Multiple rows per claim represent different modules replaced.
Group by (vin, claim_number, period, project) to aggregate:
  - serial_number: flatten into single list
  - cost columns: sum
  - TF-applied costs: pre-computed at row level, then summed
  - total_cost: uses total_cost_source (원본 spec/aeki 값)
  - other columns: first()
Currency is USD → exchange_rate_to_usd = 1.0.
"""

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

    # 1. Group by vin + claim_number + period + project (each row = 1 module)
    df = (
        unified
        .group_by("vin", "claim_number", "period", "project")
        .agg(
            pl.first("repair_date"),
            pl.first("mileage"),
            pl.first("mileage_type"),
            pl.first("country"),
            pl.first("market"),
            pl.first("supplier_code"),
            pl.first("invoice_seg"),
            pl.first("document_number"),
            pl.first("invoiceDate"),
            pl.first("currency"),
            pl.first("filename_invoice"),
            pl.first("dtc_llm"),
            pl.first("dtc").alias("dtc_raw"),
            # Sum costs (each row = per-module cost)
            pl.col("labor_cost").sum(),
            pl.col("material_cost").sum().alias("part_cost"),
            (pl.col("markup_cost").fill_null(0.0) + pl.col("handling_cost").fill_null(0.0)).sum().alias("extra_cost"),
            pl.col("total_cost_source").sum().alias("total_cost"),
            # Sum pre-computed TF costs (TF는 row-level에서 이미 적용됨)
            pl.col("labor_cost_tf").sum(),
            pl.col("material_cost_tf").sum().alias("part_cost_tf"),
            (pl.col("markup_cost_tf").fill_null(0.0) + pl.col("handling_cost_tf").fill_null(0.0)).sum().alias("extra_cost_tf"),
            pl.col("total_cost_source_tf").sum().alias("total_cost_tf"),
            # Flatten arrays (append all serial_numbers into one list)
            pl.col("serial_number").flatten().alias("serial_number_agg"),
        )
    )

    # 2. Compute derived columns
    df = df.with_columns(
        # repair_event_pk
        pl.when(pl.col("repair_date").is_not_null())
        .then(pl.concat_str([
            pl.lit(Customer.VOLVO + "-"), pl.col("vin"), pl.lit("-"), pl.col("repair_date").cast(pl.Utf8),
        ]))
        .otherwise(None)
        .alias(WarrantyClaim.repair_event_pk),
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
            pl.lit("-"), pl.col("project").fill_null(""),
        ]).alias(WarrantyClaim.claim_pk),
        pl.col("claim_number").alias(WarrantyClaim.claim_id),
        pl.col("vin").alias(WarrantyClaim.vin),
        pl.lit(Customer.VOLVO).alias(WarrantyClaim.customer_id),
        pl.when(
            (pl.col("project") == "519H") & pl.col("dtc_raw").list.join(",").fill_null("").str.contains("LRDV")
        )
        .then(pl.lit("Specific"))
        .otherwise(pl.lit("General"))
        .alias(WarrantyClaim.claim_category),
        pl.col(WarrantyClaim.repair_event_pk),
        pl.col("mileage").alias(WarrantyClaim.mileage),
        pl.col("mileage_type").alias(WarrantyClaim.mileage_type),
        pl.col("repair_date").alias(WarrantyClaim.repair_date),
        pl.lit(None).cast(pl.Date).alias(WarrantyClaim.occurrence_date),
        pl.lit(None).cast(pl.Date).alias(WarrantyClaim.received_date),
        pl.col("country").alias(WarrantyClaim.country),
        pl.col("market").alias(WarrantyClaim.market),
        # document_number가 없는 경우: supplier_code-invoice_seg-period 규칙으로 invoice_id 생성
        pl.when(pl.col("document_number").is_not_null())
        .then(pl.col("document_number"))
        .otherwise(pl.concat_str([
            pl.col("supplier_code").replace({"30676": "WA", "27556": "OC"}), pl.lit("-"),
            pl.col("invoice_seg"), pl.lit("-"),
            pl.col("period"),
        ]))
        .alias(WarrantyClaim.invoice_id),
        # document_number가 없는 경우: period(YYMM) → +1 month, day=20으로 invoice_date 파생
        pl.when(pl.col("document_number").is_not_null())
        .then(pl.col("invoiceDate"))
        .otherwise(
            pl.concat_str([
                pl.lit("20"),
                pl.col("period").str.slice(0, 2),
                pl.lit("-"),
                pl.col("period").str.slice(2, 2),
                pl.lit("-20"),
            ])
            .str.to_date("%Y-%m-%d", strict=False)
            .dt.offset_by("1mo")
        )
        .alias(WarrantyClaim.invoice_date),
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
        pl.col("total_cost_tf").alias(WarrantyClaim.total_cost_tf),
        (pl.col("labor_cost_tf") * exchange_rate).alias(WarrantyClaim.labor_cost_usd_tf),
        (pl.col("part_cost_tf") * exchange_rate).alias(WarrantyClaim.part_cost_usd_tf),
        (pl.col("extra_cost_tf") * exchange_rate).alias(WarrantyClaim.extra_cost_usd_tf),
        (pl.col("total_cost_tf") * exchange_rate).alias(WarrantyClaim.total_cost_usd_tf),
        pl.col("serial_number_final").alias(WarrantyClaim.serial_number),
        pl.col("dtc_llm").alias(WarrantyClaim.dtc),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.voc),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.city),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.state),
        pl.col("filename_invoice").alias(WarrantyClaim.invoice_filename),
    ).collect()

    result = result.with_columns(
        pl.col(WarrantyClaim.mileage_type).replace(MILEAGE_TYPE_MAP),
        pl.col("^.*cost.*$").round(2),
    )
    output_dataset.write_table(result)
