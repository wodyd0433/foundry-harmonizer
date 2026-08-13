"""PSA Master Table — QMS-compatible claim-level flat table from PSA_Invoice_Normalized.

Source
------
  PSA_Invoice_Normalized  (campaign + RMA unified data)

Granularity
-----------
  One row per claim_id (tag_number for campaign / claim_number for RMA).

Column mapping
--------------
  claim_id              <- claim_id
  vin                   <- vin
  vehicle_name          <- vehicle
  assembly_date         <- production_date (campaign) / vehicle_production_date (RMA)
  warranty_start_date   <- warranty_start_date
  vehicle_received_date <- repair_date   (no separate vehicle intake date in PSA)
  customer_id           <- "PSA"
  mileage               <- mileage       (String -> Int64)
  mileage_type          <- "kilometer"   (PSA always km)
  repair_date           <- repair_date
  occurrence_date       <- repair_date   (no separate defect occurrence date in PSA)
  received_date         <- accounting_date
  country               <- country
  market                <- country
  invoice_id            <- invoice_id
  invoice_date          <- accounting_date
  project               <- project
  part_number           <- spare_part_number (RMA only; null for campaign)
  serial_number         <- [bms_new_id ?? bms_id]
  dtc                   <- [defect_mode normalized] (RMA with defect_mode only)
  voc                   <- voc_cd
  comment               <- Commentaire_Diagnostic_atelier (dealer tech comment)
  city                  <- city
  state                 <- null
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.master_table import MasterTable

_NORMALIZE: dict[str, str] = {
    "MAVD-NTF":                                    "MAVD",
    "MAVD - NTF":                                  "MAVD",
    "MAVD/RDV":                                    "MAVD",
    "MAVD -NTF":                                   "MAVD",
    "RdV":                                         "RDV",
    "RDV-NTF":                                     "RDV",
    "RDV-NRCF":                                    "RDV",
    "SRS Punctured":                               "RDV",
    "SRS Puncture":                                "RDV",
    "SRS Folded":                                  "RDV",
    "CellVoltDeviation":                           "CellVoltageDeviation",
    "CellUnderVoltAlarm":                          "CellVoltageDeviation",
    "CellOverVoltAlarm":                           "CellVoltageDeviation",
    "Cell Voltage Deviation":                      "CellVoltageDeviation",
    "PackVoltDeviation":                           "CellVoltageDeviation",
    "SocUnderAvailableRangeFault":                 "CellVoltageDeviation",
    "Soc_UnderAvailableRangeFault":                "CellVoltageDeviation",
    "Isulation issue":                             "Isolation issue",
    "HVIsolationErrorOnBattery":                   "Isolation issue",
    "Fuse Open":                                   "FuseOpen",
    "Fuse blown by overcurrent":                   "FuseOpen",
    "Fuse melt down by current":                   "FuseOpen",
    "Fuse burnt by overcurrent":                   "FuseOpen",
    "PosRelayStuckOpen":                           "PosRelayStuckClose",
    "PositiveRelayStuckOpen - Vishay diode issue": "PosRelayStuckClose",
    "Relay issue":                                 "PosRelayStuckClose",
    "Loss of comm between BMIC and MCU":           "LossOfCommBetweenMMCUandBMIC",
    "TBMU comunication issue":                     "LossOfCommBetweenMMCUandBMIC",
    "LossOfCommBetweenMMCUandExtADC ":             "LossOfCommBetweenMMCUandExtADC",
    "Second Protection":                           "SecondProtection",
    "5V ISO voltage is out of range":              "ISO_5V_OutOfRange",
    "Cathode tab folded":                          "Cathode tab torn",
    "Lead weak welding":                           "PhysicalCellDamage",
    "InletTempLineShortGND":                       "TempSensorFault",
    "ModuleTempLineShortVCC":                      "TempSensorFault",
    "MVLineOpen":                                  "CellLineOpen",
    "ASIC - EOS":                                  "ASICFailure",
    "Main MCU rom check":                          "MCUFirmwareError",
}


@transform.using(
    output=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing"
        "/Datasets/Customers/PSA/Harmonized/PSA Master Table",
        checks=MasterTable.checks(),
    ),
    psa_normalized=Input("ri.foundry.main.dataset.c067f526-567a-4ef9-b8fd-b7cc9197213f"),
)
def compute(output: LightweightOutput, psa_normalized: LightweightInput) -> None:
    df = psa_normalized.polars()

    # Step 1: parse dates
    # Guard: vehicle_production_date may not exist in the Normalized dataset
    _assembly_exprs = [pl.col("production_date").str.to_date("%Y-%m-%d", strict=False)]
    if "vehicle_production_date" in df.columns:
        _assembly_exprs.append(pl.col("vehicle_production_date").str.to_date("%Y-%m-%d", strict=False))

    df = df.with_columns(
        pl.col("repair_date")
          .str.to_date("%Y-%m-%d", strict=False)
          .alias("_repair_date"),
        pl.col("accounting_date")
          .str.to_date("%Y-%m-%d", strict=False)
          .alias("_accounting_date"),
        pl.coalesce(_assembly_exprs).alias("_assembly_date"),
        pl.col("warranty_start_date")
          .str.to_date("%Y-%m-%d", strict=False)
          .alias("_warranty_start_date"),
    )

    # Step 2: mileage String -> Int64
    df = df.with_columns(
        pl.col("mileage")
          .cast(pl.Float64, strict=False)
          .round(0)
          .cast(pl.Int64, strict=False)
          .alias("_mileage"),
    )

    # Step 3: serial_number — bms_new_id first, else bms_id, wrap in list
    df = df.with_columns(
        pl.coalesce(["bms_new_id", "bms_id"]).alias("_bms_serial"),
    )
    df = df.with_columns(
        pl.when(pl.col("_bms_serial").is_not_null())
          .then(pl.concat_list(pl.col("_bms_serial")))
          .otherwise(pl.lit(None, dtype=pl.List(pl.Utf8)))
          .alias("_serial_number"),
    )

    # Step 4: dtc — normalise defect_mode, wrap in list (RMA only)
    df = df.with_columns(
        pl.coalesce([
            pl.col("defect_mode").str.strip_chars().replace(_NORMALIZE, default=None),
            pl.col("defect_mode").str.strip_chars(),
        ]).alias("_defect_mode"),
    )
    df = df.with_columns(
        pl.when(
            pl.col("claim_type").is_in(["rma", "rma_general", "rma_specific"])
            & pl.col("_defect_mode").is_not_null()
        )
        .then(pl.concat_list(pl.col("_defect_mode")))
        .otherwise(pl.lit(None, dtype=pl.List(pl.Utf8)))
        .alias("_dtc"),
    )

    # Step 5: final select -> MasterTable schema
    result = df.select(
        pl.col("claim_id").alias(MasterTable.claim_id),
        pl.col("vin").alias(MasterTable.vin),
        pl.col("vehicle").alias(MasterTable.vehicle_name),
        pl.col("_assembly_date").alias(MasterTable.assembly_date),
        pl.col("_warranty_start_date").alias(MasterTable.warranty_start_date),
        pl.col("_repair_date").alias(MasterTable.vehicle_received_date),
        pl.lit(Customer.PSA).alias(MasterTable.customer_id),
        pl.col("_mileage").alias(MasterTable.mileage),
        pl.lit("kilometer").alias(MasterTable.mileage_type),
        pl.col("_repair_date").alias(MasterTable.repair_date),
        pl.col("_repair_date").alias(MasterTable.occurrence_date),
        pl.col("_accounting_date").alias(MasterTable.received_date),
        pl.col("country_name").alias(MasterTable.country_name),
        pl.col("country_ISO_alpha2").alias(MasterTable.country_ISO_alpha2),
        pl.col("country_ISO_alpha2").alias(MasterTable.market),
        pl.col("invoice_id").alias(MasterTable.invoice_id),
        pl.col("_accounting_date").alias(MasterTable.invoice_date),
        pl.col("project").alias(MasterTable.project),
        pl.col("spare_part_number").alias(MasterTable.part_number),
        pl.col("_serial_number").alias(MasterTable.serial_number),
        pl.col("_dtc").alias(MasterTable.dtc),
        # voc_code: PSA는 voc_cd 를 voc 로 사용 중 → 별도 코드 컬럼 없음 (null)
        pl.lit(None).cast(pl.Utf8).alias(MasterTable.voc_code),
        pl.col("voc_cd").alias(MasterTable.voc),
        pl.col("Commentaire_Diagnostic_atelier").alias(MasterTable.comment),
        pl.col("city").alias(MasterTable.city),
        pl.lit(None).cast(pl.Utf8).alias(MasterTable.state),
    )

    output.write_table(result)
