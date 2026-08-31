"""PAG Master Table — Common Table 기반 QMS Master Table 생성.

Common Table (vin + claimNo + debit_note_number 단위)을 그대로 유지하여
MasterTable 스키마에 맞춰 출력합니다.

Column mapping:
    claim_id              ← claimNo
    vin                   ← vin
    vehicle_name          ← model (orderTypeDesignation)
    assembly_date         ← dateOfManufacture  (String → Date)
    warranty_start_date   ← dateOfSale          (String → Date)
    vehicle_received_date ← null (미제공)
    customer_id           ← customer_id ("PAG")
    mileage               ← mileage
    mileage_type          ← mileageType
    repair_date           ← repairStartDate     (String → Date)
    occurrence_date       ← customerComplaintDate (String → Date)
    received_date         ← vehicleAcceptanceDate (String → Date)
    country               ← dealer_country
    market                ← region
    invoice_id            ← transaction_number
    invoice_date          ← service_date         (이미 Date)
    project               ← project
    part_number           ← part_installed        (List → first element)
    serial_number         ← removed_serial        (List(Utf8))
    dtc                   ← dtc_code               (List(Utf8))
    voc_code              ← voc_code               (현재 null)
    voc                   ← tech_comment           (실제 VOC 확보 전까지의 임시 매핑)
    comment               ← null (미제공)
    city                  ← city
    state                 ← null (미제공)
"""
import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.master_table import MasterTable
from ..shared import MILEAGE_TYPE_MAP, DEFAULT_MILEAGE_TYPE


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.fad7875b-958c-4228-9895-5a6b96c9d8cc",
        checks=MasterTable.checks(),
    ),
    common_table=Input("ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357"),
)
def compute(
    output_dataset: LightweightOutput,
    common_table: LightweightInput,
) -> None:
    df = common_table.polars(lazy=True)

    # ------------------------------------------------------------------
    # Common Table은 (vin, claimNo, debit_note_number) 단위.
    # Master Table도 동일한 granularity를 유지하여 1:1 매핑.
    # ------------------------------------------------------------------
    master_df = df.select(
        pl.col("claimNo").alias(MasterTable.claim_id),
        pl.col("vin").alias(MasterTable.vin),
        pl.col("model").alias(MasterTable.vehicle_name),
        pl.col("dateOfManufacture")
        .str.to_date("%Y-%m-%d", strict=False)
        .alias(MasterTable.assembly_date),
        pl.col("dateOfSale")
        .str.to_date("%Y-%m-%d", strict=False)
        .alias(MasterTable.warranty_start_date),
        pl.lit(None).cast(pl.Date).alias(MasterTable.vehicle_received_date),
        pl.col("customer_id").alias(MasterTable.customer_id),
        pl.col("mileage").alias(MasterTable.mileage),
        pl.col("mileageType").replace(MILEAGE_TYPE_MAP).fill_null(DEFAULT_MILEAGE_TYPE).alias(MasterTable.mileage_type),
        pl.col("repairStartDate")
        .str.to_date("%Y-%m-%d", strict=False)
        .alias(MasterTable.repair_date),
        pl.col("customerComplaintDate")
        .str.to_date("%Y-%m-%d", strict=False)
        .alias(MasterTable.occurrence_date),
        pl.col("vehicleAcceptanceDate")
        .str.to_date("%Y-%m-%d", strict=False)
        .alias(MasterTable.received_date),
        pl.col("country_name").alias(MasterTable.country_name),
        pl.col("country_ISO_alpha2").alias(MasterTable.country_ISO_alpha2),
        pl.col("region").alias(MasterTable.market),
        pl.col("transaction_number").alias(MasterTable.invoice_id),
        pl.col("service_date").alias(MasterTable.invoice_date),
        pl.col("project").alias(MasterTable.project),
        pl.col("part_installed").list.first().alias(MasterTable.part_number),
        pl.col("removed_serial").alias(MasterTable.serial_number),
        pl.col("dtc_code").alias(MasterTable.dtc),
        # voc_code: PAG 원본에 아직 VOC 코드가 없어 Common Table에서도 null이다.
        pl.col("voc_code").alias(MasterTable.voc_code),
        # voc: Common Table의 voc는 아직 비어 있으므로, 기존 동작을 유지하기 위해
        # tech_comment(딜러가 남긴 고장 위치/증상 텍스트)를 그대로 내보낸다.
        # Common Table의 voc에 실제 고객 진술이 채워지면 이 매핑을 voc로 바꾸고
        # tech_comment는 MasterTable.comment로 옮긴다.
        pl.col("tech_comment").alias(MasterTable.voc),
        pl.lit(None).cast(pl.Utf8).alias(MasterTable.comment),
        pl.col("city").alias(MasterTable.city),
        pl.lit(None).cast(pl.Utf8).alias(MasterTable.state),
    )

    output_dataset.write_table(master_df)
