"""BMW Master Table — QMS-compatible claim-level flat table from bmw_enriched.

One row per Claim_ID with vehicle info, dates, part/serial/DTC info.
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.master_table import MasterTable


def _build_master_table(lazy_df: pl.LazyFrame) -> pl.DataFrame:
    """Shared transformation logic for BMW master table."""
    return (
        lazy_df.group_by("Claim_ID")
        .agg(
            pl.first("VIN"),
            pl.first("Series"),
            pl.first("Production_date"),
            pl.first("Registration_date"),
            pl.first("Country"),
            pl.first("Mileage"),
            pl.first("Mileage_type"),
            pl.first("Repair_date"),
            pl.first("_source_filename"),
            pl.first("Project"),
            pl.first("Spare_part_number"),
            pl.col("Serial_part_number").alias("serial_number_agg"),
            pl.first("Defect_code"),
            pl.first("Defect_description"),
        )
        .with_columns(
            # serial_number: collect non-null part serials into a list
            pl.col("serial_number_agg").list.drop_nulls().alias("serial_number_raw"),
            # dtc: single defect code → list
            pl.when(pl.col("Defect_code").is_not_null() & (pl.col("Defect_code") != ""))
            .then(pl.concat_list(pl.col("Defect_code")))
            .otherwise(pl.lit(None, dtype=pl.List(pl.Utf8)))
            .alias("dtc_list"),
        )
        .with_columns(
            pl.when(pl.col("serial_number_raw").list.len() > 0)
            .then(pl.col("serial_number_raw"))
            .otherwise(pl.lit(None, dtype=pl.List(pl.Utf8)))
            .alias("serial_number_final"),
        )
        .select(
            pl.col("Claim_ID").alias(MasterTable.claim_id),
            pl.col("VIN").alias(MasterTable.vin),
            pl.col("Series").alias(MasterTable.vehicle_name),
            pl.col("Production_date").alias(MasterTable.assembly_date),
            pl.col("Registration_date").alias(MasterTable.warranty_start_date),
            pl.lit(None).cast(pl.Date).alias(MasterTable.vehicle_received_date),
            pl.lit(Customer.BMW).alias(MasterTable.customer_id),
            pl.col("Mileage").alias(MasterTable.mileage),
            pl.col("Mileage_type").alias(MasterTable.mileage_type),
            pl.col("Repair_date").alias(MasterTable.repair_date),
            pl.lit(None).cast(pl.Date).alias(MasterTable.occurrence_date),
            pl.lit(None).cast(pl.Date).alias(MasterTable.received_date),
            pl.col("Country").alias(MasterTable.country),
            pl.col("Country").alias(MasterTable.market),
            pl.col("_source_filename").str.extract(r"YEI-LG_Energy_Solution-(\d{4})-MD_").alias(MasterTable.invoice_id),
            pl.col("_source_filename")
            .str.extract(r"-MD_(\d{4}-\d{2}-\d{2})")
            .str.to_date("%Y-%m-%d")
            .alias(MasterTable.invoice_date),
            pl.col("Project").alias(MasterTable.project),
            pl.col("Spare_part_number").alias(MasterTable.part_number),
            pl.col("serial_number_final").alias(MasterTable.serial_number),
            pl.col("dtc_list").alias(MasterTable.dtc),
            pl.col("Defect_description").alias(MasterTable.voc),
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.comment),
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.city),
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.state),
        )
        .collect()
    )


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.f993957d-e0ba-4800-bdbf-8340f4c37156",
        checks=MasterTable.checks(),
    ),
    bmw_enriched=Input("ri.foundry.main.dataset.81115616-22ad-45f5-8df9-a1ff06f8f330"),
)
def compute_1(output_dataset: LightweightOutput, bmw_enriched: LightweightInput):
    result = _build_master_table(bmw_enriched.polars(lazy=True))
    output_dataset.write_table(result)


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.7f979953-de22-4923-a54e-d0c27c8d72f3",
        checks=MasterTable.checks(),
    ),
    bmw_enriched=Input("ri.foundry.main.dataset.6994bf0f-3d35-4ecf-9900-42c257e49a01"),
)
def compute_2(output_dataset: LightweightOutput, bmw_enriched: LightweightInput):
    result = _build_master_table(bmw_enriched.polars(lazy=True))
    output_dataset.write_table(result)
