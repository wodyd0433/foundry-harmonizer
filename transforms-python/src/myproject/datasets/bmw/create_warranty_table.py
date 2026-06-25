"""BMW Warranty Claim — from bmw_enriched (single invoice type, line-item aggregation).

BMW invoice structure:
  - Each row represents a spare part line item (Line_No).
  - Labor_Cost (Remuneration_cost), Handling_Charge, Surcharge are claim-level
    values repeated on every line → use first().
  - Part_Cost (Replacement_costs) is line-level → use sum().
  - technical_factor = 0.50 (stored as fraction, not percentage like JLR).
  - currency_code = "EUR", exchange_rate_to_usd = 1.09 (from enriched).
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.warranty_claim import WarrantyClaim
from ..shared import MILEAGE_TYPE_MAP


def _build_warranty_claim(lazy_df: pl.LazyFrame) -> pl.DataFrame:
    """Shared transformation logic for BMW warranty claim."""
    df = (
        lazy_df.group_by("Claim_ID")
        .agg(
            pl.first("VIN"),
            pl.first("Mileage"),
            pl.first("Mileage_type"),
            pl.first("Repair_date"),
            pl.first("Country"),
            pl.first("Application_number"),
            pl.first("Credit_note_date"),
            pl.first("Project"),
            pl.first("Labor_Cost"),
            pl.col("Part_Cost").sum().alias("part_cost_sum"),
            pl.first("Handling_Charge"),
            pl.first("Surcharge"),
            pl.first("currency_code"),
            pl.first("technical_factor"),
            pl.first("exchange_rate_to_usd"),
            pl.first("Defect_code"),
            pl.first("Defect_description"),
            pl.col("Serial_part_number").alias("serial_number_agg"),
            pl.first("_source_filename"),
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
        .with_columns(
            # repair_event_pk: BMW-{VIN}-{Repair_date}
            pl.when(pl.col("Repair_date").is_not_null())
            .then(
                pl.concat_str(
                    [
                        pl.lit(Customer.BMW + "-"),
                        pl.col("VIN"),
                        pl.lit("-"),
                        pl.col("Repair_date").cast(pl.Utf8),
                    ]
                )
            )
            .otherwise(None)
            .alias(WarrantyClaim.repair_event_pk),
            # dtc: wrap single Defect_code into a list
            pl.when(pl.col("Defect_code").is_not_null() & (pl.col("Defect_code") != ""))
            .then(pl.concat_list(pl.col("Defect_code")))
            .otherwise(pl.lit(None, dtype=pl.List(pl.Utf8)))
            .alias("dtc_list"),
            # serial_number: drop null/empty strings from collected list
            pl.col("serial_number_agg").list.drop_nulls().alias("serial_number_raw"),
        )
        .with_columns(
            pl.when(pl.col("serial_number_raw").list.len() > 0)
            .then(pl.col("serial_number_raw"))
            .otherwise(pl.lit(None, dtype=pl.List(pl.Utf8)))
            .alias("serial_number_final"),
        )
        .select(
            pl.concat_str([pl.lit("BMW-"), pl.col("VIN"), pl.lit("-"), pl.col("Claim_ID")]).alias(
                WarrantyClaim.claim_pk
            ),
            pl.col("Claim_ID").alias(WarrantyClaim.claim_id),
            pl.col("VIN").alias(WarrantyClaim.vin),
            pl.lit(Customer.BMW).alias(WarrantyClaim.customer_id),
            pl.lit("General").alias(WarrantyClaim.claim_category),
            pl.col(WarrantyClaim.repair_event_pk),
            pl.col("Mileage").alias(WarrantyClaim.mileage),
            pl.col("Mileage_type").alias(WarrantyClaim.mileage_type),
            pl.col("Repair_date").alias(WarrantyClaim.repair_date),
            pl.lit(None).cast(pl.Date).alias(WarrantyClaim.occurrence_date),
            pl.lit(None).cast(pl.Date).alias(WarrantyClaim.received_date),
            pl.col("Country").alias(WarrantyClaim.country),
            pl.col("Country").alias(WarrantyClaim.market),
            pl.col("_source_filename")
            .str.extract(r"YEI-LG_Energy_Solution-(\d{4})-MD_")
            .alias(WarrantyClaim.invoice_id),
            pl.col("_source_filename")
            .str.extract(r"-MD_(\d{4}-\d{2}-\d{2})")
            .str.to_date("%Y-%m-%d")
            .alias(WarrantyClaim.invoice_date),
            pl.col("Project").alias(WarrantyClaim.project),
            pl.col("Labor_Cost").alias(WarrantyClaim.labor_cost),
            pl.col("part_cost_sum").alias(WarrantyClaim.part_cost),
            pl.col("extra_cost").alias(WarrantyClaim.extra_cost),
            pl.col("total_cost").alias(WarrantyClaim.total_cost),
            pl.col("currency_code").alias(WarrantyClaim.currency_code),
            pl.col("exchange_rate_to_usd").alias(WarrantyClaim.exchange_rate_to_usd),
            (pl.col("Labor_Cost") * pl.col("exchange_rate_to_usd")).alias(WarrantyClaim.labor_cost_usd),
            (pl.col("part_cost_sum") * pl.col("exchange_rate_to_usd")).alias(WarrantyClaim.part_cost_usd),
            (pl.col("extra_cost") * pl.col("exchange_rate_to_usd")).alias(WarrantyClaim.extra_cost_usd),
            (pl.col("total_cost") * pl.col("exchange_rate_to_usd")).alias(WarrantyClaim.total_cost_usd),
            pl.col("labor_cost_tf").alias(WarrantyClaim.labor_cost_tf),
            pl.col("part_cost_tf").alias(WarrantyClaim.part_cost_tf),
            pl.col("extra_cost_tf").alias(WarrantyClaim.extra_cost_tf),
            (pl.col("labor_cost_tf") + pl.col("part_cost_tf") + pl.col("extra_cost_tf")).alias(
                WarrantyClaim.total_cost_tf
            ),
            (pl.col("labor_cost_tf") * pl.col("exchange_rate_to_usd")).alias(WarrantyClaim.labor_cost_usd_tf),
            (pl.col("part_cost_tf") * pl.col("exchange_rate_to_usd")).alias(WarrantyClaim.part_cost_usd_tf),
            (pl.col("extra_cost_tf") * pl.col("exchange_rate_to_usd")).alias(WarrantyClaim.extra_cost_usd_tf),
            (
                (pl.col("labor_cost_tf") + pl.col("part_cost_tf") + pl.col("extra_cost_tf"))
                * pl.col("exchange_rate_to_usd")
            ).alias(WarrantyClaim.total_cost_usd_tf),
            pl.col("serial_number_final").alias(WarrantyClaim.serial_number),
            pl.col("dtc_list").alias(WarrantyClaim.dtc),
            pl.col("Defect_description").alias(WarrantyClaim.voc),
            pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.city),
            pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.state),
            pl.col("_source_filename").alias(WarrantyClaim.invoice_filename),
        )
    )

    result = df.collect()
    result = result.with_columns(pl.col(WarrantyClaim.mileage_type).replace(MILEAGE_TYPE_MAP))
    return result


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.4e06b41b-3688-4430-b6e3-8757cb3b473c",
        checks=WarrantyClaim.checks(),
    ),
    bmw_enriched=Input("ri.foundry.main.dataset.81115616-22ad-45f5-8df9-a1ff06f8f330"),
)
def compute_1(output_dataset: LightweightOutput, bmw_enriched: LightweightInput):
    result = _build_warranty_claim(bmw_enriched.polars(lazy=True))
    output_dataset.write_table(result)


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.eb3e81c7-1606-44b0-bff4-bd2a848e9032",
        checks=WarrantyClaim.checks(),
    ),
    bmw_enriched=Input("ri.foundry.main.dataset.6994bf0f-3d35-4ecf-9900-42c257e49a01"),
)
def compute_2(output_dataset: LightweightOutput, bmw_enriched: LightweightInput):
    result = _build_warranty_claim(bmw_enriched.polars(lazy=True))
    output_dataset.write_table(result)
