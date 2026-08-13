"""BMW Master Table — QMS-compatible claim-level flat table from warranty_claim + vehicle.

Pipeline dependency:
  1. claim_part_item, claim_labor_item, claim_extra_item (from bmw_enriched)
  2. warranty_claim (from bmw_enriched + item tables)
  3. repair_event (from warranty_claim)
  4. master_table (this file) — from warranty_claim + vehicle

One row per Claim_ID with vehicle info, dates, part/serial/DTC info.
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.master_table import MasterTable


def _build_master_table(warranty_df: pl.DataFrame, vehicle_df: pl.DataFrame) -> pl.DataFrame:
    """Build master table from warranty claims joined with vehicle info."""
    master_df = warranty_df.join(vehicle_df, on="vin", how="left").select(
        pl.col("claim_id").alias(MasterTable.claim_id),
        pl.col("vin").alias(MasterTable.vin),
        pl.col("model").alias(MasterTable.vehicle_name),
        pl.col("assembly_date").alias(MasterTable.assembly_date),
        pl.col("warranty_start_date").alias(MasterTable.warranty_start_date),
        pl.lit(None).cast(pl.Date).alias(MasterTable.vehicle_received_date),
        pl.col("customer_id").alias(MasterTable.customer_id),
        pl.col("mileage").alias(MasterTable.mileage),
        pl.col("mileage_type").alias(MasterTable.mileage_type),
        pl.col("repair_date").alias(MasterTable.repair_date),
        pl.col("occurrence_date").alias(MasterTable.occurrence_date),
        pl.col("received_date").alias(MasterTable.received_date),
        pl.col("country_name").alias(MasterTable.country_name),
        pl.col("country_ISO_alpha2").alias(MasterTable.country_ISO_alpha2),
        pl.col("market").alias(MasterTable.market),
        pl.col("invoice_id").alias(MasterTable.invoice_id),
        pl.col("invoice_date").alias(MasterTable.invoice_date),
        pl.col("project").alias(MasterTable.project),
        pl.lit(None).cast(pl.Utf8).alias(MasterTable.part_number),
        pl.col("serial_number").alias(MasterTable.serial_number),
        pl.col("dtc").alias(MasterTable.dtc),
        # voc_code: BMW 원본에 VOC 코드 없음 → null
        pl.lit(None).cast(pl.Utf8).alias(MasterTable.voc_code),
        pl.col("voc").alias(MasterTable.voc),
        pl.lit(None).cast(pl.Utf8).alias(MasterTable.comment),
        pl.lit(None).cast(pl.Utf8).alias(MasterTable.city),
        pl.lit(None).cast(pl.Utf8).alias(MasterTable.state),
    )
    return master_df


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.f993957d-e0ba-4800-bdbf-8340f4c37156",
        checks=MasterTable.checks(),
    ),
    bmw_warranty_claim=Input("ri.foundry.main.dataset.4e06b41b-3688-4430-b6e3-8757cb3b473c"),
    bmw_vehicle=Input("ri.foundry.main.dataset.6eec846c-588c-4a17-9c9b-05d90e0dba10"),
)
def compute_1(
    output_dataset: LightweightOutput,
    bmw_warranty_claim: LightweightInput,
    bmw_vehicle: LightweightInput,
):
    result = _build_master_table(bmw_warranty_claim.polars(), bmw_vehicle.polars())
    output_dataset.write_table(result)


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.7f979953-de22-4923-a54e-d0c27c8d72f3",
        checks=MasterTable.checks(),
    ),
    bmw_warranty_claim=Input("ri.foundry.main.dataset.eb3e81c7-1606-44b0-bff4-bd2a848e9032"),
    bmw_vehicle=Input("ri.foundry.main.dataset.df0586d1-0561-4b8c-bef1-eafa738d7482"),
)
def compute_2(
    output_dataset: LightweightOutput,
    bmw_warranty_claim: LightweightInput,
    bmw_vehicle: LightweightInput,
):
    result = _build_master_table(bmw_warranty_claim.polars(), bmw_vehicle.polars())
    output_dataset.write_table(result)
