"""BMW Warranty Claim — built from bmw_enriched + aggregated costs from claim item tables.

Pipeline dependency:
  1. claim_part_item, claim_labor_item, claim_extra_item (from bmw_enriched)
  2. warranty_claim (this file) — aggregates costs from item tables
  3. repair_event (from warranty_claim)
  4. master_table (from warranty_claim + vehicle)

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


def _build_warranty_claim(
    lazy_df: pl.LazyFrame,
    labor_items_df: pl.DataFrame,
    part_items_df: pl.DataFrame,
    extra_items_df: pl.DataFrame,
) -> pl.DataFrame:
    """Build BMW warranty claim table from enriched data + aggregated item costs."""
    # -----------------------------------------------------------
    # 1. Build base claim-level data from bmw_enriched
    # -----------------------------------------------------------
    base_claims = (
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
            pl.first("currency_code"),
            pl.first("technical_factor"),
            pl.first("exchange_rate_to_usd"),
            pl.first("Defect_code"),
            pl.first("Defect_description"),
            pl.col("Serial_part_number").alias("serial_number_agg"),
            pl.first("_source_filename"),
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
            # claim_pk
            pl.concat_str([pl.lit("BMW-"), pl.col("VIN"), pl.lit("-"), pl.col("Claim_ID")]).alias(
                WarrantyClaim.claim_pk
            ),
        )
        .with_columns(
            pl.when(pl.col("serial_number_raw").list.len() > 0)
            .then(pl.col("serial_number_raw"))
            .otherwise(pl.lit(None, dtype=pl.List(pl.Utf8)))
            .alias("serial_number_final"),
        )
        .collect()
    )

    # -----------------------------------------------------------
    # 2. Aggregate costs from item tables (same pattern as FCA)
    # -----------------------------------------------------------
    labor_costs = labor_items_df.group_by("claim_pk").agg(
        pl.col("labor_cost").sum().alias(WarrantyClaim.labor_cost),
        pl.col("labor_cost_usd").sum().alias(WarrantyClaim.labor_cost_usd),
        pl.col("labor_cost_tf").sum().alias(WarrantyClaim.labor_cost_tf),
        pl.col("labor_cost_usd_tf").sum().alias(WarrantyClaim.labor_cost_usd_tf),
    )

    part_costs = part_items_df.group_by("claim_pk").agg(
        pl.col("part_cost").sum().alias(WarrantyClaim.part_cost),
        pl.col("part_cost_usd").sum().alias(WarrantyClaim.part_cost_usd),
        pl.col("part_cost_tf").sum().alias(WarrantyClaim.part_cost_tf),
        pl.col("part_cost_usd_tf").sum().alias(WarrantyClaim.part_cost_usd_tf),
    )

    extra_costs = extra_items_df.group_by("claim_pk").agg(
        pl.col("extra_cost").sum().alias(WarrantyClaim.extra_cost),
        pl.col("extra_cost_usd").sum().alias(WarrantyClaim.extra_cost_usd),
        pl.col("extra_cost_tf").sum().alias(WarrantyClaim.extra_cost_tf),
        pl.col("extra_cost_usd_tf").sum().alias(WarrantyClaim.extra_cost_usd_tf),
    )

    # Currency metadata from item tables
    currency_by_claim = (
        pl.concat(
            [
                labor_items_df.select("claim_pk", "currency_code", "exchange_rate_to_usd"),
                part_items_df.select("claim_pk", "currency_code", "exchange_rate_to_usd"),
                extra_items_df.select("claim_pk", "currency_code", "exchange_rate_to_usd"),
            ]
        )
        .filter(pl.col("currency_code").is_not_null())
        .group_by("claim_pk")
        .agg(
            pl.col("currency_code").mode().first().alias(WarrantyClaim.currency_code),
            pl.col("exchange_rate_to_usd").mean().alias(WarrantyClaim.exchange_rate_to_usd),
        )
    )

    # -----------------------------------------------------------
    # 3. Join costs with base claims
    # -----------------------------------------------------------
    result = (
        base_claims.join(labor_costs, on=WarrantyClaim.claim_pk, how="left")
        .join(part_costs, on=WarrantyClaim.claim_pk, how="left")
        .join(extra_costs, on=WarrantyClaim.claim_pk, how="left")
        .join(currency_by_claim, on=WarrantyClaim.claim_pk, how="left")
        .with_columns(
            pl.col(WarrantyClaim.labor_cost).fill_null(0.0),
            pl.col(WarrantyClaim.part_cost).fill_null(0.0),
            pl.col(WarrantyClaim.extra_cost).fill_null(0.0),
            pl.col(WarrantyClaim.labor_cost_usd).fill_null(0.0),
            pl.col(WarrantyClaim.part_cost_usd).fill_null(0.0),
            pl.col(WarrantyClaim.extra_cost_usd).fill_null(0.0),
            pl.col(WarrantyClaim.labor_cost_tf).fill_null(0.0),
            pl.col(WarrantyClaim.part_cost_tf).fill_null(0.0),
            pl.col(WarrantyClaim.extra_cost_tf).fill_null(0.0),
            pl.col(WarrantyClaim.labor_cost_usd_tf).fill_null(0.0),
            pl.col(WarrantyClaim.part_cost_usd_tf).fill_null(0.0),
            pl.col(WarrantyClaim.extra_cost_usd_tf).fill_null(0.0),
        )
        .with_columns(
            (
                pl.col(WarrantyClaim.labor_cost) + pl.col(WarrantyClaim.part_cost) + pl.col(WarrantyClaim.extra_cost)
            ).alias(WarrantyClaim.total_cost),
            (
                pl.col(WarrantyClaim.labor_cost_usd)
                + pl.col(WarrantyClaim.part_cost_usd)
                + pl.col(WarrantyClaim.extra_cost_usd)
            ).alias(WarrantyClaim.total_cost_usd),
            (
                pl.col(WarrantyClaim.labor_cost_tf)
                + pl.col(WarrantyClaim.part_cost_tf)
                + pl.col(WarrantyClaim.extra_cost_tf)
            ).alias(WarrantyClaim.total_cost_tf),
            (
                pl.col(WarrantyClaim.labor_cost_usd_tf)
                + pl.col(WarrantyClaim.part_cost_usd_tf)
                + pl.col(WarrantyClaim.extra_cost_usd_tf)
            ).alias(WarrantyClaim.total_cost_usd_tf),
        )
    )

    # -----------------------------------------------------------
    # 4. Final select
    # -----------------------------------------------------------
    result = result.select(
        pl.col(WarrantyClaim.claim_pk),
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
        pl.col("_source_filename").str.extract(r"YEI-LG_Energy_Solution-(\d{4})-MD_").alias(WarrantyClaim.invoice_id),
        pl.col("_source_filename")
        .str.extract(r"-MD_(\d{4}-\d{2}-\d{2})")
        .str.to_date("%Y-%m-%d")
        .alias(WarrantyClaim.invoice_date),
        pl.col("Project").alias(WarrantyClaim.project),
        pl.col(WarrantyClaim.labor_cost),
        pl.col(WarrantyClaim.part_cost),
        pl.col(WarrantyClaim.extra_cost),
        pl.col(WarrantyClaim.total_cost),
        pl.col(WarrantyClaim.currency_code),
        pl.col(WarrantyClaim.exchange_rate_to_usd),
        pl.col(WarrantyClaim.labor_cost_usd),
        pl.col(WarrantyClaim.part_cost_usd),
        pl.col(WarrantyClaim.extra_cost_usd),
        pl.col(WarrantyClaim.total_cost_usd),
        pl.col(WarrantyClaim.labor_cost_tf),
        pl.col(WarrantyClaim.part_cost_tf),
        pl.col(WarrantyClaim.extra_cost_tf),
        pl.col(WarrantyClaim.total_cost_tf),
        pl.col(WarrantyClaim.labor_cost_usd_tf),
        pl.col(WarrantyClaim.part_cost_usd_tf),
        pl.col(WarrantyClaim.extra_cost_usd_tf),
        pl.col(WarrantyClaim.total_cost_usd_tf),
        pl.col("serial_number_final").alias(WarrantyClaim.serial_number),
        pl.col("dtc_list").alias(WarrantyClaim.dtc),
        pl.col("Defect_description").alias(WarrantyClaim.voc),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.city),
        pl.lit(None).cast(pl.Utf8).alias(WarrantyClaim.state),
        pl.col("_source_filename").alias(WarrantyClaim.invoice_filename),
    )

    result = result.with_columns(pl.col(WarrantyClaim.mileage_type).replace(MILEAGE_TYPE_MAP))
    return result


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.4e06b41b-3688-4430-b6e3-8757cb3b473c",
        checks=WarrantyClaim.checks(),
    ),
    bmw_enriched=Input("ri.foundry.main.dataset.81115616-22ad-45f5-8df9-a1ff06f8f330"),
    bmw_claim_labor_items=Input("ri.foundry.main.dataset.a92b0ac3-0a92-4d32-9762-afd32a7f4032"),
    bmw_claim_part_items=Input("ri.foundry.main.dataset.9570d43d-31e1-4079-9917-d2f227e77811"),
    bmw_claim_extra_items=Input("ri.foundry.main.dataset.6e7cc1c5-2c8e-4fcd-8a23-a4a427ffc021"),
)
def compute_1(
    output_dataset: LightweightOutput,
    bmw_enriched: LightweightInput,
    bmw_claim_labor_items: LightweightInput,
    bmw_claim_part_items: LightweightInput,
    bmw_claim_extra_items: LightweightInput,
):
    result = _build_warranty_claim(
        bmw_enriched.polars(lazy=True),
        bmw_claim_labor_items.polars(),
        bmw_claim_part_items.polars(),
        bmw_claim_extra_items.polars(),
    )
    output_dataset.write_table(result)


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.eb3e81c7-1606-44b0-bff4-bd2a848e9032",
        checks=WarrantyClaim.checks(),
    ),
    bmw_enriched=Input("ri.foundry.main.dataset.6994bf0f-3d35-4ecf-9900-42c257e49a01"),
    bmw_claim_labor_items=Input("ri.foundry.main.dataset.7b563a34-167f-4f2c-a283-ec955cbd19d7"),
    bmw_claim_part_items=Input("ri.foundry.main.dataset.814fbf1f-c2ad-41c6-88e5-bd2d5bf74acb"),
    bmw_claim_extra_items=Input("ri.foundry.main.dataset.11d89b20-3448-427f-8f8a-46e87ebd7cec"),
)
def compute_2(
    output_dataset: LightweightOutput,
    bmw_enriched: LightweightInput,
    bmw_claim_labor_items: LightweightInput,
    bmw_claim_part_items: LightweightInput,
    bmw_claim_extra_items: LightweightInput,
):
    result = _build_warranty_claim(
        bmw_enriched.polars(lazy=True),
        bmw_claim_labor_items.polars(),
        bmw_claim_part_items.polars(),
        bmw_claim_extra_items.polars(),
    )
    output_dataset.write_table(result)
