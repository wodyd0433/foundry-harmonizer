"""Build PSA DTC Code table from PSA_Invoice_Normalized.

PSA does NOT use traditional ECU-style DTC codes.
Instead, PSA RMA invoices record `defect_mode` — a free-text fault mode label.

Campaign (1st / 2nd / 3rd recall / corrosion) data has NO defect_mode field
(campaign Excel files contain only cost/VIN/BMS data, not fault diagnostics).
These are excluded from this DTC reference table.

Source
------
  PSA_Invoice_Normalized  (RMA claims only, defect_mode IS NOT NULL)

Mapping to DtcCode + PSA-extended schema
-----------------------------------------
  defect_mode (normalized)  → code_short   PK: normalised canonical form
  defect_mode               → code_long    same as code_short (no long/short split in PSA)
  voc_nm (VOC category)     → description  English VOC classification name
  "BMS"                     → ecu          all PSA claims are HV battery / BMS related
  null                      → failure_type PSA has no failure-type sub-code
  English tech description  → tech_comment per-code English technical explanation
                                           (pre-defined dictionary; fallback to
                                            representative Commentaire_Diagnostic_atelier)

Normalisation
-------------
Many defect_mode values are spelling variants of the same fault.
_NORMALIZE maps every known variant to a canonical code_short value before
deduplication.  Unknown values are kept as-is.
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from myproject.schemas.dtc_code import DtcCode

_BASE = "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/PSA"

# ── 1. defect_mode 정규화: 오탈자 / 이형 → 표준 코드 ──────────────────────────
# Canonical form is the value; all variants (keys) map to that canonical value.
_NORMALIZE: dict[str, str] = {
    # MAVD variants
    "MAVD-NTF":                                          "MAVD",
    "MAVD - NTF":                                        "MAVD",
    "MAVD/RDV":                                          "MAVD",
    "MAVD -NTF":                                         "MAVD",
    # RDV variants (including physical cell structural failures)
    "RdV":                                               "RDV",
    "RDV-NTF":                                           "RDV",
    "RDV-NRCF":                                          "RDV",
    "SRS Punctured":                                     "RDV",
    "SRS Puncture":                                      "RDV",
    "SRS Folded":                                        "RDV",
    # Cell voltage variants
    "CellVoltDeviation":                                 "CellVoltageDeviation",
    "CellUnderVoltAlarm":                                "CellVoltageDeviation",
    "CellOverVoltAlarm":                                 "CellVoltageDeviation",
    "Cell Voltage Deviation":                            "CellVoltageDeviation",
    "PackVoltDeviation":                                 "CellVoltageDeviation",
    "SocUnderAvailableRangeFault":                       "CellVoltageDeviation",
    "Soc_UnderAvailableRangeFault":                      "CellVoltageDeviation",
    # Isolation variants
    "Isulation issue":                                   "Isolation issue",
    "HVIsolationErrorOnBattery":                         "Isolation issue",
    # Fuse variants
    "Fuse Open":                                         "FuseOpen",
    "Fuse blown by overcurrent":                         "FuseOpen",
    "Fuse melt down by current":                         "FuseOpen",
    "Fuse burnt by overcurrent":                         "FuseOpen",
    # Relay variants
    "PosRelayStuckOpen":                                 "PosRelayStuckClose",
    "PositiveRelayStuckOpen - Vishay diode issue":       "PosRelayStuckClose",
    "Relay issue":                                       "PosRelayStuckClose",
    # Communication variants
    "Loss of comm between BMIC and MCU":                 "LossOfCommBetweenMMCUandBMIC",
    "TBMU comunication issue":                           "LossOfCommBetweenMMCUandBMIC",
    "LossOfCommBetweenMMCUandExtADC ":                   "LossOfCommBetweenMMCUandExtADC",  # trailing space
    # Second protection variants
    "Second Protection":                                 "SecondProtection",
    # 5V isolation
    "5V ISO voltage is out of range":                    "ISO_5V_OutOfRange",
    # Physical cell damage variants
    "Cathode tab folded":                                "Cathode tab torn",
    "Lead weak welding":                                 "PhysicalCellDamage",
    # Temperature sensor
    "InletTempLineShortGND":                             "TempSensorFault",
    "ModuleTempLineShortVCC":                            "TempSensorFault",
    # Other
    "MVLineOpen":                                        "CellLineOpen",
    "ASIC - EOS":                                        "ASICFailure",
    "Main MCU rom check":                                "MCUFirmwareError",
}

# ── 2. description 매핑 (code_short → English VOC classification) ────────────
_DESCRIPTION: dict[str, str] = {
    "MAVD":                           "[Common] Safety Diagnostics (MAVD)",
    "RDV":                            "[Common] Safety Diagnostics (RdV)",
    "CellVoltageDeviation":           "[Common] Low Voltage (Cell Deviation)",
    "Isolation issue":                "[Common] Isolation Failure",
    "FuseOpen":                       "[Pack, Module, BMS] Blown Fuse",
    "PosRelayStuckClose":             "[Pack, Module, BMS] Stucked BDU/Junction Box (Relay stuck closed/open)",
    "LossOfCommBetweenMMCUandBMIC":   "[Pack, Module, BMS] Loss of Communication",
    "LossOfCommBetweenMMCUandExtADC": "[Pack, Module, BMS] Loss of Communication",
    "TempSensorFault":                "[Pack, Module, BMS] Abnormal Temperature",
    "SecondProtection":               "[Pack, Module] Other Specific Parts DTC",
    "CurrentSensorError":             "[Pack, Module] Other Specific Parts DTC",
    "CellLineOpen":                   "[Pack, Module] Other Specific Parts DTC",
    "ISO_5V_OutOfRange":              "[Pack, Module] Other Specific Parts DTC",
    "Cathode tab torn":               "[Common] Safety Diagnostics (MAVD)",
    "PhysicalCellDamage":             "[Common] Safety Diagnostics (MAVD)",
    "ASICFailure":                    "[Pack, Module] Other Specific Parts DTC",
    "MCUFirmwareError":               "[Pack, Module] Other Specific Parts DTC",
}

# ── 3. tech_comment: 코드별 영문 기술 설명 ─────────────────────────────────────
# Pre-defined English technical descriptions for all known PSA defect modes.
# For unmapped / novel codes, the representative Commentaire_Diagnostic_atelier
# text is used as fallback (already semi-technical; full LLM translation pending).
_TECH_COMMENT: dict[str, str] = {
    "MAVD": (
        "MAVD (Minimum Acceptable Voltage Deviation): BMS detected that one or more cells "
        "dropped below the minimum acceptable voltage threshold. Safety shutdown triggered "
        "to prevent cell damage or thermal runaway. Battery pack replacement required."
    ),
    "RDV": (
        "RDV (Rapid Discharge Voltage / Resistance-Discharge Voltage): BMS detected an "
        "abnormally rapid cell voltage discharge or internal short-circuit indicator. "
        "Safety protection (RdV diagnostic) triggered; battery pack replaced to prevent "
        "thermal runaway risk. Includes SRS (Separator) structural failures such as "
        "puncture and folding events."
    ),
    "CellVoltageDeviation": (
        "Cell voltage deviation between cells exceeded BMS threshold. Imbalance in cell "
        "state-of-charge (SoC) detected, or one or more cells showing under/over-voltage. "
        "BMS triggered warning or protection alarm. Includes SoC out-of-range faults, "
        "CellUnderVoltAlarm, and pack-level voltage anomalies."
    ),
    "Isolation issue": (
        "High-voltage (HV) isolation resistance between the battery pack and vehicle chassis "
        "fell below the minimum safety threshold. Possible insulation degradation, moisture "
        "ingress, or physical damage to HV wiring. Isolation monitoring by BMS triggered "
        "vehicle safe-mode or shutdown. Includes HVIsolationErrorOnBattery fault code."
    ),
    "FuseOpen": (
        "Main HV fuse blown open due to overcurrent, short-circuit, or thermal event in the "
        "battery pack. Battery pack power circuit permanently interrupted. Fuse replacement "
        "and root-cause investigation (e.g., cell short, external load fault) required."
    ),
    "PosRelayStuckClose": (
        "Battery junction relay (BDU main contactor) malfunction: relay stuck in closed or "
        "open position. BMS unable to properly connect or disconnect the HV circuit. "
        "Includes positive/negative relay faults and Vishay diode-related relay issues. "
        "Battery junction box (BDU) replacement typically required."
    ),
    "LossOfCommBetweenMMCUandBMIC": (
        "CAN communication failure between Battery Master MCU (MMCU) and Battery Monitoring "
        "IC (BMIC). BMS unable to read individual cell voltages and temperatures, disabling "
        "cell-level protection. Also covers TBMU (Thermal Battery Management Unit) "
        "communication failures and BMIC-MCU communication loss reported by dealer."
    ),
    "LossOfCommBetweenMMCUandExtADC": (
        "CAN communication failure between Battery Master MCU (MMCU) and External ADC "
        "module. BMS measurement circuit communication interrupted, affecting current and "
        "voltage sensing accuracy."
    ),
    "TempSensorFault": (
        "Battery temperature sensor fault: module temperature sensor line shorted to VCC "
        "supply voltage (ModuleTempLineShortVCC), or coolant inlet temperature sensor line "
        "shorted to ground (InletTempLineShortGND). Thermal management system unable to "
        "accurately monitor cell/module temperatures, disabling thermal protection."
    ),
    "SecondProtection": (
        "BMS second-level (hardware) protection circuit activated. Primary software protection "
        "was insufficient or bypassed; secondary hardware circuit triggered to prevent further "
        "damage or safety risk. Indicates a severe underlying fault condition."
    ),
    "CurrentSensorError": (
        "Battery current sensor reading error or out-of-range signal. BMS unable to accurately "
        "measure charge/discharge current, affecting SoC calculation, power limits, and "
        "protection logic."
    ),
    "CellLineOpen": (
        "Cell or module voltage sensing wire open circuit detected. BMS unable to monitor one "
        "or more individual cell/module voltages, disabling cell-level protection. Includes "
        "MVLineOpen (module voltage line open circuit) variant."
    ),
    "ISO_5V_OutOfRange": (
        "Isolated 5V internal power supply voltage out of specification. BMS internal power "
        "supply fault affecting sensor circuits, signal conditioning, and ASIC operation. "
        "Includes '5V ISO voltage is out of range' fault description."
    ),
    "Cathode tab torn": (
        "Physical damage to cathode tab inside battery cell: tab torn or structurally deformed "
        "(folded). Manufacturing or aging defect causing increased internal resistance, voltage "
        "drop (MAVD-type), or internal short circuit risk. Cell replacement required."
    ),
    "PhysicalCellDamage": (
        "Physical defect identified in battery cell or module: includes weak weld on cell lead "
        "connections causing high contact resistance and potential disconnection under load. "
        "Structural cell integrity issue requiring cell or module replacement."
    ),
    "ASICFailure": (
        "ASIC (Application-Specific Integrated Circuit) failure within BMS. Includes EOS "
        "(Electrical Over-Stress) events causing permanent damage to the monitoring IC. "
        "BMS circuit board replacement required."
    ),
    "MCUFirmwareError": (
        "BMS main MCU firmware or ROM integrity check failed. Possible firmware corruption, "
        "flash memory error, or checksum mismatch in the master controller. BMS ECU "
        "reprogramming or replacement required."
    ),
}


@transform.using(
    output=Output(f"{_BASE}/Harmonized/PSA DTC Code"),
    psa_normalized=Input("ri.foundry.main.dataset.c067f526-567a-4ef9-b8fd-b7cc9197213f"),
)
def compute(output: LightweightOutput, psa_normalized: LightweightInput) -> None:
    # ── Step 1: RMA 클레임 중 defect_mode가 있는 행만 추출 ────────────────────
    # Campaign data (1st/2nd/3rd/corrosion) has no defect_mode → excluded.
    df = (
        psa_normalized.polars()
        .filter(
            pl.col("claim_type").is_in(["rma", "rma_general", "rma_specific"])
            & pl.col("defect_mode").is_not_null()
        )
        .select("defect_mode", "Commentaire_Diagnostic_atelier")
        .with_columns(pl.col("defect_mode").str.strip_chars())
    )

    # ── Step 2: defect_mode 정규화 → code_short ────────────────────────────
    # Variants in _NORMALIZE → canonical code_short; unknowns kept as-is.
    df = df.with_columns(
        pl.coalesce([
            pl.col("defect_mode").replace(_NORMALIZE, default=None),
            pl.col("defect_mode"),
        ]).alias("code_short")
    )

    # ── Step 3: code_short별 대표 tech_comment 후보 수집 (사전 미등록 코드용) ─
    # Collect the single most frequent non-null Commentaire_Diagnostic_atelier
    # per code_short to use as an English fallback for novel/unmapped defect modes.
    comment_repr = (
        df
        .filter(pl.col("Commentaire_Diagnostic_atelier").is_not_null())
        .group_by("code_short")
        .agg(
            pl.col("Commentaire_Diagnostic_atelier")
            .value_counts(sort=True)
            .first()
            .struct.field("Commentaire_Diagnostic_atelier")
            .alias("_repr_comment")
        )
    )

    # ── Step 4: code_short 기준 중복 제거 ──────────────────────────────────
    # Keep one row per canonical code; preserve original defect_mode for code_long.
    unique_codes = (
        df
        .select("code_short", "defect_mode")
        .unique(subset=["code_short"])
        .join(comment_repr, on="code_short", how="left")
    )

    # ── Step 5: DtcCode 컬럼 + PSA 전용 tech_comment 계산 ─────────────────
    result = unique_codes.with_columns(
        # description: VOC 분류명 (영어)
        pl.col("code_short")
        .replace(_DESCRIPTION, default=None)
        .alias(DtcCode.description),

        # ecu: 모든 PSA 클레임은 HV 배터리 / BMS 관련
        pl.lit("BMS").alias(DtcCode.ecu),

        # failure_type: PSA에 없음
        pl.lit(None).cast(pl.Utf8).alias(DtcCode.failure_type),

        # tech_comment: 사전 정의 영어 설명 우선, 없으면 representative comment
        pl.coalesce([
            pl.col("code_short").replace(_TECH_COMMENT, default=None),
            pl.col("_repr_comment"),
        ]).alias("tech_comment"),
    )

    # ── Step 6: 최종 컬럼 정렬 ────────────────────────────────────────────
    # Standard DtcCode columns (code_short, code_long, description, ecu, failure_type)
    # + PSA-specific tech_comment.
    # merge_dtc_code.py uses .select(DtcCode.SCHEMA.names()) so tech_comment is
    # preserved in this PSA-only dataset but excluded from the merged DTC Code output.
    result = result.select(
        pl.col("code_short").alias(DtcCode.code_short),
        pl.col("defect_mode").alias(DtcCode.code_long),
        pl.col(DtcCode.description),
        pl.col(DtcCode.ecu),
        pl.col(DtcCode.failure_type),
        pl.col("tech_comment"),
    )

    output.write_table(result)
