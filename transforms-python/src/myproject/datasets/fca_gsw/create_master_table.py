"""
FCA GSW Master Table — Harmonizer Stage 6
==========================================
Creates Master Table (QMS-compatible) from GSW Warranty Claim + GSW Vehicle
+ GSW_Invoice_Harmonizer_Ready (for part_number, serial_number, dtc_description).

Input  : FCA GSW Warranty Claim  (WarrantyClaim.SCHEMA)
         FCA GSW Vehicle         (Vehicle.SCHEMA)
         GSW_Invoice_Harmonizer_Ready (for part_number, serial_number, comment)
Output : FCA GSW Master Table    (24 cols, MasterTable.SCHEMA)

Key differences from FCA DT/RU Master Table:
  - DT/RU: 3-way JOIN (Warranty Claim + Vehicle + Vehicle Report)
  - GSW:   3-way JOIN (Warranty Claim + Vehicle + GSW Ready)
           Vehicle Report NOT needed — serial_number(pack_id), dtc, voc
           already in Warranty Claim via Stage 5 matching.
  - part_number: DT/RU ← VehicleReport; GSW ← invoice spare_part_number
  - serial_number: DT/RU ← composite "part_number-TESIG"; GSW ← pack_id (LG 내부 ID)
  - occurrence_date: DT/RU = null; GSW = 접수 등록일 (repair_date 이후 가능, 정상)
  - voc: DT/RU = null; GSW has values
  - comment: DT/RU = null; GSW = dtc_description (Technician Comments)
  - invoice_id: GSW = null (pre-invoice 단계, invoice_id 확인 불가)
  - invoice_date: GSW = accounting_date (회계 정산 확정일, debit_not_date에서 변경)
  - mileage_type: GSW = "km" (DT/RU = "M")
  - market: GSW = market_code (DT/RU = "U")

Confirmed mapping (2026-04-07):
  (1)  claim_id               = WarrantyClaim.claim_id       (incident_number)
  (2)  vin                    = WarrantyClaim.vin             (harmonizer_vin; VIN 불가 시 chassis 사용)
  (3)  vehicle_name           = Vehicle.model                 (car_description)
  (4)  assembly_date          = Vehicle.assembly_date         (car_production_date)
  (5)  warranty_start_date    = Vehicle.warranty_start_date   (harmonizer_warranty_start_date)
  (6)  vehicle_received_date  = null                          (GSW/DT/RU 모두 없음)
  (7)  customer_id            = WarrantyClaim.customer_id     ("FCA")
  (8)  mileage                = WarrantyClaim.mileage         (km)
  (9)  mileage_type           = WarrantyClaim.mileage_type    ("km" 고정, harmonizer_mileage_type)
  (10) repair_date            = WarrantyClaim.repair_date
  (11) occurrence_date        = WarrantyClaim.occurrence_date (접수 등록일, repair_date 이후 허용)
  (12) received_date          = null                          (GSW에 없음)
  (13) country                = WarrantyClaim.country         (harmonizer_market)
  (14) market                 = WarrantyClaim.market          (market_code)
  (15) invoice_id             = null                           (pre-invoice, 확인 불가)
  (16) invoice_date           = WarrantyClaim.invoice_date    (accounting_date, 회계 정산 확정일)
  (17) project                = WarrantyClaim.project         ("GSW")
  (18) part_number            = GSW Ready spare_part_number   (invoice 파트번호)
  (19) serial_number          = WarrantyClaim.serial_number   (pack_id, LG 내부 Pack ID)
  (20) dtc                    = WarrantyClaim.dtc
  (21) voc                    = WarrantyClaim.voc
  (22) comment                = GSW Ready dtc_description     (List[String], Technician Comments)
  (23) city                   = WarrantyClaim.city            (PAMIR 시스템 도시 정보)
  (24) state                  = WarrantyClaim.state           (null 고정, GSW는 유럽 인보이스)
"""

from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.master_table import MasterTable


# ---------------------------------------------------------------------------
# I/O (RID only — path 사용 금지)
# ---------------------------------------------------------------------------

@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.13af73e3-fbc2-4511-ae70-ad988d3fe824",
        checks=MasterTable.checks(),
    ),
    warranty_dataset=Input("ri.foundry.main.dataset.f8e3d108-d407-4ca3-8fc5-74807d552c04"),
    vehicle_dataset=Input("ri.foundry.main.dataset.9dafd95a-0b19-488d-870a-4759c197a3cb"),
    gsw_ready=Input("ri.foundry.main.dataset.15a48b44-7b01-4f2e-82c4-ba93b7bbdff7"),
)
def compute(
    output_dataset: LightweightOutput,
    warranty_dataset: LightweightInput,
    vehicle_dataset: LightweightInput,
    gsw_ready: LightweightInput,
):
    war_df   = warranty_dataset.polars()
    veh_df   = vehicle_dataset.polars()
    ready_df = gsw_ready.polars()

    # -----------------------------------------------------------
    # 1. GSW Ready → part_number + comment (dtc_description)
    #    Join key: harmonizer_claim_pk = claim_pk (in Warranty Claim)
    #    part_number  : spare_part_number (invoice 파트번호, 20자리 숫자)
    #    comment      : dtc_description (Technician Comments, List[String])
    # -----------------------------------------------------------
    ready_extra = (
        ready_df.select(
            pl.col("harmonizer_claim_pk").alias("claim_pk"),
            pl.col("spare_part_number").alias(MasterTable.part_number),
            pl.col("dtc_description"),
        )
        .unique(subset=["claim_pk"])
    )

    # -----------------------------------------------------------
    # 2. Warranty Claim + Vehicle JOIN on VIN
    # -----------------------------------------------------------
    master_df = war_df.join(veh_df, on="vin", how="left")

    # -----------------------------------------------------------
    # 3. Join part_number + comment from GSW Ready
    # -----------------------------------------------------------
    master_df = master_df.join(ready_extra, on="claim_pk", how="left")

    # -----------------------------------------------------------
    # 4. Final select — 24열 확정 매핑 (2026-04-07)
    # -----------------------------------------------------------
    master_df = master_df.select(

        # ── (1) claim_id ─────────────────────────────────────────
        pl.col(MasterTable.claim_id),

        # ── (2) vin ───────────────────────────────────────────────
        pl.col(MasterTable.vin),

        # ── (3) vehicle_name ─────────────────────────────────────
        pl.col("model").alias(MasterTable.vehicle_name),

        # ── (4) assembly_date ────────────────────────────────────
        pl.col(MasterTable.assembly_date),

        # ── (5) warranty_start_date ──────────────────────────────
        pl.col(MasterTable.warranty_start_date),

        # ── (6) vehicle_received_date ────────────────────────────
        pl.col("customer_delivery_date").alias(MasterTable.vehicle_received_date),

        # ── (7) customer_id ──────────────────────────────────────
        pl.col(MasterTable.customer_id),

        # ── (8) mileage ──────────────────────────────────────────
        pl.col(MasterTable.mileage),

        # ── (9) mileage_type ─────────────────────────────────────
        pl.col(MasterTable.mileage_type),

        # ── (10) repair_date ─────────────────────────────────────
        pl.col(MasterTable.repair_date),

        # ── (11) occurrence_date ─────────────────────────────────
        pl.col(MasterTable.occurrence_date),

        # ── (12) received_date ───────────────────────────────────
        pl.col(MasterTable.received_date),

        # ── (13-14) standardized country ─────────────────────────
        pl.col(MasterTable.country_name),
        pl.col(MasterTable.country_ISO_alpha2),

        # ── (15) market ──────────────────────────────────────────
        pl.col(MasterTable.market),

        # ── (15) invoice_id ──────────────────────────────────────
        pl.col(MasterTable.invoice_id),

        # ── (16) invoice_date ────────────────────────────────────
        pl.col(MasterTable.invoice_date),

        # ── (17) project ─────────────────────────────────────────
        pl.col(MasterTable.project),

        # ── (18) part_number ─────────────────────────────────────
        pl.col(MasterTable.part_number),

        # ── (19) serial_number ───────────────────────────────────
        # WarrantyClaim already has List[String]; MasterTable now expects List[String]
        pl.col("serial_number").alias(MasterTable.serial_number),

        # ── (20) dtc ─────────────────────────────────────────────
        pl.col(MasterTable.dtc),

        # ── (21a) voc_code ───────────────────────────────────────
        # GSW 원본에 VOC 코드 없음 → null
        pl.lit(None).cast(pl.Utf8).alias(MasterTable.voc_code),

        # ── (21) voc ─────────────────────────────────────────────
        pl.col(MasterTable.voc),

        # ── (22) comment ─────────────────────────────────────────
        # dtc_description (List[String]) → String 변환 (" | " 구분자)
        pl.when(pl.col("dtc_description").is_not_null())
          .then(pl.col("dtc_description").list.join(" | "))
          .otherwise(pl.lit(None))
          .alias(MasterTable.comment),

        # ── (23) city ────────────────────────────────────────────
        # PAMIR-sourced city (city_pamir → Warranty Claim city)
        pl.col(MasterTable.city),

        # ── (24) state ───────────────────────────────────────────
        # GSW에 state 정보 없음 — null 고정
        pl.col(MasterTable.state),
    )

    output_dataset.write_table(master_df)
