"""
Audi Field General Master Table — Harmonizer
==============================================
Creates Master Table (QMS-compatible) from Warranty Claim + Vehicle + Part Item.

Input  : Audi FG Warranty Claim  (ri.foundry.main.dataset.c84c6c14)
         Audi FG Vehicle         (ri.foundry.main.dataset.eb4ddd57)
         Audi FG Claim Part Item (ri.foundry.main.dataset.7c0a9d1d)
Output : Audi FG Master Table    (24 cols, MasterTable.SCHEMA)

Mapping (confirmed 2026-07-10):
  (1)  claim_id               = WarrantyClaim.claim_id
  (2)  vin                    = WarrantyClaim.vin
  (3)  vehicle_name           = Vehicle.model (typ platform code)
  (4)  assembly_date          = Vehicle.assembly_date (pro_datum)
  (5)  warranty_start_date    = Vehicle.warranty_start_date (MIN zu_datum)
  (6)  vehicle_received_date  = Vehicle.customer_delivery_date (NULL)
  (7)  customer_id            = WarrantyClaim.customer_id ("AUDI")
  (8)  mileage                = WarrantyClaim.mileage (km)
  (9)  mileage_type           = WarrantyClaim.mileage_type ("km")
  (10) repair_date            = WarrantyClaim.repair_date
  (11) occurrence_date        = WarrantyClaim.occurrence_date (NULL)
  (12) received_date          = WarrantyClaim.received_date (NULL)
  (13) country                = WarrantyClaim.country
  (14) market                 = WarrantyClaim.market
  (15) invoice_id             = WarrantyClaim.invoice_id
  (16) invoice_date           = WarrantyClaim.invoice_date
  (17) project                = WarrantyClaim.project
  (18) part_number            = ClaimPartItem.part_number (JOIN on claim_pk)
  (19) serial_number          = WarrantyClaim.serial_number (NULL)
  (20) dtc                    = WarrantyClaim.dtc (NULL)
  (21) voc                    = WarrantyClaim.voc (NULL)
  (22) comment                = NULL
  (23) city                   = WarrantyClaim.city (NULL)
  (24) state                  = WarrantyClaim.state (NULL)
"""

from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.master_table import MasterTable


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.90db68b1-365f-4b30-af35-80c1ea4c290c",
        checks=MasterTable.checks("Audi FG"),
    ),
    warranty_dataset=Input("ri.foundry.main.dataset.c84c6c14-a283-4d6d-84cf-c03610793018"),
    vehicle_dataset=Input("ri.foundry.main.dataset.eb4ddd57-6692-4cfb-9ae4-3ade58c6d589"),
    part_dataset=Input("ri.foundry.main.dataset.7c0a9d1d-91a7-4e3d-8714-65afcccb8f7c"),
)
def compute(
    output_dataset: LightweightOutput,
    warranty_dataset: LightweightInput,
    vehicle_dataset: LightweightInput,
    part_dataset: LightweightInput,
) -> None:
    war_df = warranty_dataset.polars()
    veh_df = vehicle_dataset.polars()
    part_df = part_dataset.polars()

    # -----------------------------------------------------------
    # 1. Part Item → part_number (unique per claim_pk)
    # -----------------------------------------------------------
    part_extra = (
        part_df.select(
            pl.col("claim_pk"),
            pl.col(MasterTable.part_number),
        )
        .unique(subset=["claim_pk"])
    )

    # -----------------------------------------------------------
    # 2. Warranty Claim + Vehicle JOIN on VIN
    # -----------------------------------------------------------
    master_df = war_df.join(veh_df, on="vin", how="left", suffix="_veh")

    # -----------------------------------------------------------
    # 3. Join part_number from Part Item
    # -----------------------------------------------------------
    master_df = master_df.join(part_extra, on="claim_pk", how="left")

    # -----------------------------------------------------------
    # 4. Final select — 24 columns
    # -----------------------------------------------------------
    master_df = master_df.select(
        # (1) claim_id
        pl.col(MasterTable.claim_id),
        # (2) vin
        pl.col(MasterTable.vin),
        # (3) vehicle_name ← Vehicle.model
        pl.col("model").alias(MasterTable.vehicle_name),
        # (4) assembly_date ← Vehicle
        pl.col(MasterTable.assembly_date),
        # (5) warranty_start_date ← Vehicle
        pl.col(MasterTable.warranty_start_date),
        # (6) vehicle_received_date ← Vehicle.customer_delivery_date (NULL)
        pl.col("customer_delivery_date").alias(MasterTable.vehicle_received_date),
        # (7) customer_id
        pl.col(MasterTable.customer_id),
        # (8) mileage
        pl.col(MasterTable.mileage),
        # (9) mileage_type
        pl.col(MasterTable.mileage_type),
        # (10) repair_date
        pl.col(MasterTable.repair_date),
        # (11) occurrence_date (NULL)
        pl.col(MasterTable.occurrence_date),
        # (12) received_date (NULL)
        pl.col(MasterTable.received_date),
        # (13-14) standardized country
        pl.col(MasterTable.country_name),
        pl.col(MasterTable.country_ISO_alpha2),
        # (15) market
        pl.col(MasterTable.market),
        # (15) invoice_id
        pl.col(MasterTable.invoice_id),
        # (16) invoice_date
        pl.col(MasterTable.invoice_date),
        # (17) project
        pl.col(MasterTable.project),
        # (18) part_number ← Part Item
        pl.col(MasterTable.part_number),
        # (19) serial_number (NULL List)
        pl.col(MasterTable.serial_number),
        # (20) dtc (NULL List)
        pl.col(MasterTable.dtc),
        # (21a) voc_code (NULL — Audi 원본에 VOC 코드 없음)
        pl.lit(None).cast(pl.Utf8).alias(MasterTable.voc_code),
        # (21) voc (NULL)
        pl.col(MasterTable.voc),
        # (22) comment (NULL — no comment source for Audi)
        pl.lit(None).cast(pl.Utf8).alias(MasterTable.comment),
        # (23) city (NULL)
        pl.col(MasterTable.city),
        # (24) state (NULL)
        pl.col(MasterTable.state),
    )

    output_dataset.write_table(master_df)
