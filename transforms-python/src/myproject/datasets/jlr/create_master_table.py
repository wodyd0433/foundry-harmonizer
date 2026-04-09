"""JLR Master Table — Merge Quarterly + Sample Market master data."""
import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.customer import Customer
from ...schemas.master_table import MasterTable


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.de73a14b-6359-4d5d-95b7-47252b3e262d",
        checks=MasterTable.checks(),
    ),
    qtr_enriched=Input("ri.foundry.main.dataset.c0a124bf-12f2-4694-99e8-05cb2bcc68dd"),
    qtr_quarterly=Input("ri.foundry.main.dataset.65f00a5c-d4e5-4146-aeee-520aed82daa1"),
    sm_enriched=Input("ri.foundry.main.dataset.af7ae0e0-6642-49a7-8388-6736adedb60a"),
    sm_samplemarket=Input("ri.foundry.main.dataset.929645a0-be26-4532-aa34-f32f146d9f1d"),
)
def compute(
    output_dataset: LightweightOutput,
    qtr_enriched: LightweightInput,
    qtr_quarterly: LightweightInput,
    sm_enriched: LightweightInput,
    sm_samplemarket: LightweightInput,
):
    # -----------------------------------------------------------
    # 1. Quarterly master data
    # -----------------------------------------------------------
    qtr_sup = (
        qtr_quarterly.polars(lazy=True)
        .select("Claim_ID", "Invoice_ID", "Dealer_Received_Date")
        .unique(subset=["Claim_ID"])
    )

    qtr_df = (
        qtr_enriched.polars(lazy=True)
        .with_columns(
            pl.col("mileage").cast(pl.Float64, strict=False).cast(pl.Int64, strict=False),
        )
        .group_by("Claim_ID")
        .agg(
            pl.first("VIN"),
            pl.first("vehicle_name"),
            pl.first("vehicle_assembly_date"),
            pl.first("warranty_start_date"),
            pl.first("market"),
            pl.first("invoice_date"),
            pl.first("mileage"),
            pl.first("mileage_type"),
            pl.first("repair_date"),
            pl.first("occurrence_date"),
            pl.first("issue_part_number"),
            pl.first("serial_number"),
            pl.first("dtc"),
            pl.first("voc"),
            pl.first("technician_comments"),
        )
        .join(qtr_sup, on="Claim_ID", how="left")
        .with_columns(
            pl.col("vehicle_assembly_date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.assembly_date),
            pl.col("warranty_start_date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.warranty_start_date),
            pl.col("Dealer_Received_Date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.vehicle_received_date),
            pl.col("repair_date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.repair_date),
            pl.col("occurrence_date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.occurrence_date),
            pl.col("invoice_date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.invoice_date),
            pl.col("market").str.extract(r"\(([A-Z]{2,3})\)", 1).alias(MasterTable.country),
            pl.when(pl.col("dtc").is_not_null())
            .then(pl.col("dtc").str.split(", "))
            .otherwise(pl.lit(None))
            .alias("dtc_list"),
        )
        .select(
            pl.col("Claim_ID").alias(MasterTable.claim_id),
            pl.col("VIN").alias(MasterTable.vin),
            pl.col("vehicle_name").alias(MasterTable.vehicle_name),
            pl.col(MasterTable.assembly_date),
            pl.col(MasterTable.warranty_start_date),
            pl.col(MasterTable.vehicle_received_date),
            pl.lit(Customer.JLR).alias(MasterTable.customer_id),
            pl.col("mileage").alias(MasterTable.mileage),
            pl.col("mileage_type").alias(MasterTable.mileage_type),
            pl.col(MasterTable.repair_date),
            pl.col(MasterTable.occurrence_date),
            pl.col(MasterTable.vehicle_received_date).alias(MasterTable.received_date),
            pl.col(MasterTable.country),
            pl.col("market").alias(MasterTable.market),
            pl.col("Invoice_ID").alias(MasterTable.invoice_id),
            pl.col(MasterTable.invoice_date),
            pl.col("vehicle_name").str.extract(r"\(([^)]+)\)", 1).alias(MasterTable.project),
            pl.col("issue_part_number").alias(MasterTable.part_number),
            pl.col("serial_number").alias(MasterTable.serial_number),
            pl.col("dtc_list").alias(MasterTable.dtc),
            pl.col("voc").alias(MasterTable.voc),
            pl.col("technician_comments").alias(MasterTable.comment),
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.city),
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.state),
        )
    )

    # -----------------------------------------------------------
    # 2. Sample Market master data
    # -----------------------------------------------------------
    sm_sup = (
        sm_samplemarket.polars(lazy=True)
        .select("Wr_Label", "Invoice_ID", "Dealer_Received_Date")
        .unique(subset=["Wr_Label"])
    )

    sm_df = (
        sm_enriched.polars(lazy=True)
        .with_columns(
            pl.col("issue_mileage").cast(pl.Float64, strict=False).cast(pl.Int64, strict=False),
            pl.col("issue_vehicle_assembly_date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.assembly_date),
            pl.col("issue_warranty_start_date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.warranty_start_date),
            pl.col("issue_repair_date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.repair_date),
            pl.col("issue_occurrence_date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.occurrence_date),
            pl.col("issue_invoice_date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.invoice_date),
            pl.col("issue_market").str.extract(r"\(([A-Z]{2,3})\)", 1).alias(MasterTable.country),
            pl.when(pl.col("issue_dtc").is_not_null())
            .then(pl.col("issue_dtc").str.split(", "))
            .otherwise(pl.lit(None))
            .alias("dtc_list"),
        )
        .join(sm_sup, on="Wr_Label", how="left")
        .with_columns(
            pl.col("Dealer_Received_Date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.vehicle_received_date),
        )
        .select(
            pl.col("Wr_Label").alias(MasterTable.claim_id),
            pl.col("VIN").alias(MasterTable.vin),
            pl.col("issue_vehicle_name").alias(MasterTable.vehicle_name),
            pl.col(MasterTable.assembly_date),
            pl.col(MasterTable.warranty_start_date),
            pl.col(MasterTable.vehicle_received_date),
            pl.lit(Customer.JLR).alias(MasterTable.customer_id),
            pl.col("issue_mileage").alias(MasterTable.mileage),
            pl.col("issue_mileage_type").alias(MasterTable.mileage_type),
            pl.col(MasterTable.repair_date),
            pl.col(MasterTable.occurrence_date),
            pl.col(MasterTable.vehicle_received_date).alias(MasterTable.received_date),
            pl.col(MasterTable.country),
            pl.col("issue_market").alias(MasterTable.market),
            pl.col("Invoice_ID").alias(MasterTable.invoice_id),
            pl.col(MasterTable.invoice_date),
            pl.col("issue_vehicle_name").str.extract(r"\(([^)]+)\)", 1).alias(MasterTable.project),
            pl.col("issue_part_number").alias(MasterTable.part_number),
            pl.col("issue_serial_number").alias(MasterTable.serial_number),
            pl.col("dtc_list").alias(MasterTable.dtc),
            pl.col("issue_voc").alias(MasterTable.voc),
            pl.col("issue_technician_comments").alias(MasterTable.comment),
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.city),
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.state),
        )
    )

    # -----------------------------------------------------------
    # 3. Merge QTR + SM
    # -----------------------------------------------------------
    result = pl.concat([qtr_df.collect(), sm_df.collect()])
    output_dataset.write_table(result)
