"""JLR Master Table — Merge Quarterly + Sample Market master data.

v0.8: jlr_quarterly_invoice_jw / jlr_samplemarket_invoice_jw 직접 참조 제거.
  - 두 데이터셋에서 가져오던 Invoice_ID, Dealer_Received_Date 컬럼은
    v0.7 검증에서 전체 데이터 100% NULL 임이 확인됨 → pl.lit(None) 으로 대체.
  - enriched 데이터셋만 입력으로 사용 (파이프라인 단순화).
"""
import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.customer import Customer
from ...schemas.master_table import MasterTable


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.de73a14b-6359-4d5d-95b7-47252b3e262d",
        checks=MasterTable.checks(),
    ),
    qtr_enriched=Input("ri.foundry.main.dataset.01a8ad36-b5e5-4722-a80e-79f5757efd96"),  # quarterly_enriched,
    sm_enriched=Input("ri.foundry.main.dataset.d9721cdb-6a31-424b-9eb7-f691f7b5464c"),  # samplemarket_enriched,
)
def compute(
    output_dataset: LightweightOutput,
    qtr_enriched: LightweightInput,
    sm_enriched: LightweightInput,
):
    # -----------------------------------------------------------
    # 1. Quarterly master data
    # -----------------------------------------------------------
    # Invoice_ID, Dealer_Received_Date: 전체 100% NULL 확인 (v0.7)
    # → 중간 표준화 데이터셋 없이 enriched에서 직접 처리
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
        .with_columns(
            pl.col("vehicle_assembly_date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.assembly_date),
            pl.col("warranty_start_date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.warranty_start_date),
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
            pl.lit(None).cast(pl.Date).alias(MasterTable.vehicle_received_date),  # 100% NULL
            pl.lit(Customer.JLR).alias(MasterTable.customer_id),
            pl.col("mileage").alias(MasterTable.mileage),
            pl.col("mileage_type").alias(MasterTable.mileage_type),
            pl.col(MasterTable.repair_date),
            pl.col(MasterTable.occurrence_date),
            pl.lit(None).cast(pl.Date).alias(MasterTable.received_date),          # 100% NULL
            pl.col(MasterTable.country),
            pl.col("market").alias(MasterTable.market),
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.invoice_id),             # 100% NULL
            pl.col(MasterTable.invoice_date),
            pl.col("vehicle_name").str.extract(r"\(([^)]+)\)", 1).alias(MasterTable.project),
            pl.col("issue_part_number").alias(MasterTable.part_number),
            pl.when(pl.col("serial_number").is_not_null())
            .then(pl.concat_list(pl.col("serial_number")))
            .otherwise(pl.lit(None, dtype=pl.List(pl.Utf8)))
            .alias(MasterTable.serial_number),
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
    # Invoice_ID, Dealer_Received_Date: 전체 100% NULL 확인 (v0.7)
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
        .select(
            pl.col("Wr_Label").alias(MasterTable.claim_id),
            pl.col("VIN").alias(MasterTable.vin),
            pl.col("issue_vehicle_name").alias(MasterTable.vehicle_name),
            pl.col(MasterTable.assembly_date),
            pl.col(MasterTable.warranty_start_date),
            pl.lit(None).cast(pl.Date).alias(MasterTable.vehicle_received_date),  # 100% NULL
            pl.lit(Customer.JLR).alias(MasterTable.customer_id),
            pl.col("issue_mileage").alias(MasterTable.mileage),
            pl.col("issue_mileage_type").alias(MasterTable.mileage_type),
            pl.col(MasterTable.repair_date),
            pl.col(MasterTable.occurrence_date),
            pl.lit(None).cast(pl.Date).alias(MasterTable.received_date),          # 100% NULL
            pl.col(MasterTable.country),
            pl.col("issue_market").alias(MasterTable.market),
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.invoice_id),             # 100% NULL
            pl.col(MasterTable.invoice_date),
            pl.col("issue_vehicle_name").str.extract(r"\(([^)]+)\)", 1).alias(MasterTable.project),
            pl.col("issue_part_number").alias(MasterTable.part_number),
            pl.when(pl.col("issue_serial_number").is_not_null())
            .then(pl.concat_list(pl.col("issue_serial_number")))
            .otherwise(pl.lit(None, dtype=pl.List(pl.Utf8)))
            .alias(MasterTable.serial_number),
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
    sm_collected = sm_enriched.polars()
    result = pl.concat([qtr_df.collect(), sm_df.collect()]) if not sm_collected.is_empty() else qtr_df.collect()
    output_dataset.write_table(result)
