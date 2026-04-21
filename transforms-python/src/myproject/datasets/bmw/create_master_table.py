"""BMW Master Table — QMS-compatible claim-level flat table from bmw_enriched.

One row per Claim_ID with vehicle info, dates, part/serial/DTC info.
"""
import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.master_table import MasterTable


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.68d11286-3aad-406d-81ec-dd2480e3da4d",
        checks=MasterTable.checks(),
    ),
    bmw_enriched=Input("ri.foundry.main.dataset.7a077fd4-08bb-47ac-8924-b0ee16085ea6"),
)
def compute(output_dataset: LightweightOutput, bmw_enriched: LightweightInput):
    # -----------------------------------------------------------
    # 1. Group by Claim_ID; collect serial numbers as list
    # -----------------------------------------------------------
    df = (
        bmw_enriched.polars(lazy=True)
        .group_by("Claim_ID")
        .agg(
            pl.first("VIN"),
            pl.first("Series"),
            pl.first("Production_date"),
            pl.first("Registration_date"),
            pl.first("Country"),
            pl.first("Mileage"),
            pl.first("Mileage_type"),
            pl.first("Repair_date"),
            pl.first("Application_number"),
            pl.first("Credit_note_date"),
            pl.first("Model_code"),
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
            pl.col("Application_number").alias(MasterTable.invoice_id),
            pl.col("Credit_note_date").alias(MasterTable.invoice_date),
            pl.col("Model_code").alias(MasterTable.project),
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

    output_dataset.write_table(df)
