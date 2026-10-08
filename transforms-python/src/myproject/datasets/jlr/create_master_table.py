"""JLR Master Table — Merge Quarterly + Sample Market + Pack master data.

v0.8: jlr_quarterly_invoice_jw / jlr_samplemarket_invoice_jw 직접 참조 제거.
  - 두 데이터셋에서 가져오던 Invoice_ID, Dealer_Received_Date 컬럼은
    v0.7 검증에서 전체 데이터 100% NULL 임이 확인됨 → pl.lit(None) 으로 대체.
  - enriched 데이터셋만 입력으로 사용 (파이프라인 단순화).

v0.10 (2026-06-08): pack_enriched Input 추가.
  - pack_enriched(ri.foundry.main.dataset.8a97528e-...)를 세 번째 소스로 연결.
  - Part_Code → part_number, country 직접 사용, technician_comments/dtc = null.
  - Master Table은 Validation과 무관 → ClaimGuard 수치 변화 없음.
"""
import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.customer import Customer
from ...schemas.master_table import MasterTable

# 2026-10 fix: project 필드가 미등록 VIN(vehicle_name 미확인) 클레임에서 null로
# 떨어지던 버그 수정 — create_warranty_table.py는 이미
# coalesce([vehicle_name 추출, lit("X590")])로 fallback을 적용하는데, 이 파일은
# fallback 없이 추출값을 그대로 썼음(Master Table은 Validation 미참조라 ClaimGuard
# 수치에는 영향 없지만, project 컬럼 자체의 null 불일치를 일관되게 정리하기 위해
# 동일하게 수정). 상세 근거는 create_claim_labor_item_table.py 주석 참고.
_JLR_PROJECT_FALLBACK = "X590"


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.de73a14b-6359-4d5d-95b7-47252b3e262d",
        checks=MasterTable.checks(),
    ),
    qtr_enriched=Input("ri.foundry.main.dataset.01a8ad36-b5e5-4722-a80e-79f5757efd96"),   # quarterly_enriched
    sm_enriched=Input("ri.foundry.main.dataset.d9721cdb-6a31-424b-9eb7-f691f7b5464c"),    # samplemarket_enriched
    pack_enriched=Input("ri.foundry.main.dataset.8a97528e-967b-4731-ae91-3b47c91fe8d7"),  # pack_enriched (v0.10)
)
def compute(
    output_dataset: LightweightOutput,
    qtr_enriched: LightweightInput,
    sm_enriched: LightweightInput,
    pack_enriched: LightweightInput,
):
    # -----------------------------------------------------------
    # 1. Quarterly master data
    # -----------------------------------------------------------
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
            pl.first("country_name"),
            pl.first("country_ISO_alpha2"),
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
            pl.first("inv_invoice_id"),
        )
        .with_columns(
            pl.col("vehicle_assembly_date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.assembly_date),
            pl.col("warranty_start_date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.warranty_start_date),
            pl.col("repair_date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.repair_date),
            pl.col("occurrence_date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.occurrence_date),
            pl.col("invoice_date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.invoice_date),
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
            pl.lit(None).cast(pl.Date).alias(MasterTable.vehicle_received_date),
            pl.lit(Customer.JLR).alias(MasterTable.customer_id),
            pl.col("mileage").alias(MasterTable.mileage),
            pl.col("mileage_type").alias(MasterTable.mileage_type),
            pl.col(MasterTable.repair_date),
            pl.col(MasterTable.occurrence_date),
            pl.lit(None).cast(pl.Date).alias(MasterTable.received_date),
            pl.col("country_name").alias(MasterTable.country_name),
            pl.col("country_ISO_alpha2").alias(MasterTable.country_ISO_alpha2),
            pl.col("market").alias(MasterTable.market),
            pl.col("inv_invoice_id").alias(MasterTable.invoice_id),               # v0.9: enriched에서 전달
            pl.col(MasterTable.invoice_date),
            pl.coalesce([
                pl.col("vehicle_name").str.extract(r"\(([^)]+)\)", 1),
                pl.lit(_JLR_PROJECT_FALLBACK),
            ]).alias(MasterTable.project),
            pl.col("issue_part_number").alias(MasterTable.part_number),
            pl.when(pl.col("serial_number").is_not_null())
            .then(pl.concat_list(pl.col("serial_number")))
            .otherwise(pl.lit(None, dtype=pl.List(pl.Utf8)))
            .alias(MasterTable.serial_number),
            pl.col("dtc_list").alias(MasterTable.dtc),
            # voc_code: JLR 원본에 VOC 코드 없음 → null
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.voc_code),
            pl.col("voc").alias(MasterTable.voc),
            pl.col("technician_comments").alias(MasterTable.comment),
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.city),
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.state),
        )
    )

    # -----------------------------------------------------------
    # 2. Sample Market master data (v0.9: samplemarket_enriched v2.2 컬럼명 사용 — issue_ prefix 제거)
    # -----------------------------------------------------------
    sm_df = (
        sm_enriched.polars(lazy=True)
        .with_columns(
            pl.col("mileage").cast(pl.Float64, strict=False).cast(pl.Int64, strict=False),
            pl.col("vehicle_assembly_date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.assembly_date),
            pl.col("warranty_start_date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.warranty_start_date),
            pl.col("repair_date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.repair_date),
            pl.col("occurrence_date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.occurrence_date),
            pl.col("invoice_date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.invoice_date),
            pl.when(pl.col("dtc").is_not_null())
            .then(pl.col("dtc").str.split(", "))
            .otherwise(pl.lit(None))
            .alias("dtc_list"),
        )
        .select(
            pl.col("Wr_Label").alias(MasterTable.claim_id),
            pl.col("VIN").alias(MasterTable.vin),
            pl.col("vehicle_name").alias(MasterTable.vehicle_name),
            pl.col(MasterTable.assembly_date),
            pl.col(MasterTable.warranty_start_date),
            pl.lit(None).cast(pl.Date).alias(MasterTable.vehicle_received_date),
            pl.lit(Customer.JLR).alias(MasterTable.customer_id),
            pl.col("mileage").alias(MasterTable.mileage),
            pl.col("mileage_type").alias(MasterTable.mileage_type),
            pl.col(MasterTable.repair_date),
            pl.col(MasterTable.occurrence_date),
            pl.lit(None).cast(pl.Date).alias(MasterTable.received_date),
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.country_name),
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.country_ISO_alpha2),
            pl.col("market").alias(MasterTable.market),
            pl.col("inv_invoice_id").alias(MasterTable.invoice_id),               # v0.9: enriched에서 전달
            pl.col(MasterTable.invoice_date),
            pl.coalesce([
                pl.col("vehicle_name").str.extract(r"\(([^)]+)\)", 1),
                pl.lit(_JLR_PROJECT_FALLBACK),
            ]).alias(MasterTable.project),
            pl.col("issue_part_number").alias(MasterTable.part_number),
            pl.when(pl.col("serial_number").is_not_null())
            .then(pl.concat_list(pl.col("serial_number")))
            .otherwise(pl.lit(None, dtype=pl.List(pl.Utf8)))
            .alias(MasterTable.serial_number),
            pl.col("dtc_list").alias(MasterTable.dtc),
            # voc_code: JLR 원본에 VOC 코드 없음 → null
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.voc_code),
            pl.col("voc").alias(MasterTable.voc),
            pl.col("technician_comments").alias(MasterTable.comment),
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.city),
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.state),
        )
    )

    # -----------------------------------------------------------
    # 3. Pack master data (v0.10 신규)
    #    Pack 특이사항:
    #      - Part_Code → part_number (QTR의 issue_part_number 대신)
    #      - country: market regex 추출 우선, 없으면 country 컬럼 직접 사용
    #      - technician_comments 없음 → null
    #      - dtc 없음 → null (List type)
    # -----------------------------------------------------------
    pack_df = (
        pack_enriched.polars(lazy=True)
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
            pl.first("country"),
            pl.first("invoice_date"),
            pl.first("mileage"),
            pl.first("mileage_type"),
            pl.first("repair_date"),
            pl.first("occurrence_date"),
            pl.first("Part_Code"),
            pl.first("serial_number"),
            pl.first("voc"),
            pl.first("inv_invoice_id"),
        )
        .with_columns(
            pl.col("vehicle_assembly_date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.assembly_date),
            pl.col("warranty_start_date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.warranty_start_date),
            pl.col("repair_date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.repair_date),
            pl.col("occurrence_date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.occurrence_date),
            pl.col("invoice_date").str.to_date("%Y-%m-%d", strict=False).alias(MasterTable.invoice_date),
        )
        .select(
            pl.col("Claim_ID").alias(MasterTable.claim_id),
            pl.col("VIN").alias(MasterTable.vin),
            pl.col("vehicle_name").alias(MasterTable.vehicle_name),
            pl.col(MasterTable.assembly_date),
            pl.col(MasterTable.warranty_start_date),
            pl.lit(None).cast(pl.Date).alias(MasterTable.vehicle_received_date),
            pl.lit(Customer.JLR).alias(MasterTable.customer_id),
            pl.col("mileage").alias(MasterTable.mileage),
            pl.col("mileage_type").alias(MasterTable.mileage_type),
            pl.col(MasterTable.repair_date),
            pl.col(MasterTable.occurrence_date),
            pl.lit(None).cast(pl.Date).alias(MasterTable.received_date),
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.country_name),
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.country_ISO_alpha2),
            pl.col("market").alias(MasterTable.market),
            pl.col("inv_invoice_id").alias(MasterTable.invoice_id),
            pl.col(MasterTable.invoice_date),
            pl.coalesce([
                pl.col("vehicle_name").str.extract(r"\(([^)]+)\)", 1),
                pl.lit(_JLR_PROJECT_FALLBACK),
            ]).alias(MasterTable.project),
            pl.col("Part_Code").alias(MasterTable.part_number),       # Pack: Part_Code 사용
            pl.when(pl.col("serial_number").is_not_null())
            .then(pl.concat_list(pl.col("serial_number")))
            .otherwise(pl.lit(None, dtype=pl.List(pl.Utf8)))
            .alias(MasterTable.serial_number),
            pl.lit(None, dtype=pl.List(pl.Utf8)).alias(MasterTable.dtc),  # Pack: dtc 없음
            # voc_code: JLR 원본에 VOC 코드 없음 → null
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.voc_code),
            pl.col("voc").alias(MasterTable.voc),
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.comment),    # Pack: technician_comments 없음
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.city),
            pl.lit(None).cast(pl.Utf8).alias(MasterTable.state),
        )
    )

    # -----------------------------------------------------------
    # 4. Merge QTR + SM + Pack
    # -----------------------------------------------------------
    sm_collected = sm_enriched.polars()
    pack_collected = pack_enriched.polars()

    frames = [qtr_df.collect()]
    if not sm_collected.is_empty():
        frames.append(sm_df.collect())
    if not pack_collected.is_empty():
        frames.append(pack_df.collect())

    result = pl.concat(frames, how="diagonal") if len(frames) > 1 else frames[0]
    output_dataset.write_table(result)
