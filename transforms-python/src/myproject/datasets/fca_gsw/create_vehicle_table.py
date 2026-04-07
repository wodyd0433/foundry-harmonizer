"""
FCA GSW Vehicle — Harmonizer Stage 6
======================================
Creates Vehicle schema from GSW_Invoice_Harmonizer_Ready.

Input  : GSW_Invoice_Harmonizer_Ready (73 cols, ri.foundry.main.dataset.15a48b44-...)
Output : FCA GSW Vehicle              (8 cols, Vehicle.SCHEMA)

Key differences from FCA DT/RU Vehicle:
  - DT/RU: 2 separate sources (VIN Details + Vehicle DB) → dedup → full JOIN
  - GSW:   Single source (Invoice data) → group_by(vin) → dedup
  - GSW Vehicle only contains VINs that have been invoiced (949 unique VINs)
  - ~16% of VINs are short chassis (LP######) due to NO_VIN match status
  - model_year is derived from car_production_date (not available directly)
  - state maps to European country (vs US states in DT/RU)
  - sold_date and customer_delivery_date are not available in GSW

Mapping (confirmed 2026-04-07):
  vin                    = harmonizer_vin (COALESCE vin/chassis from Stage 5)
  model_year             = YEAR(car_production_date) as string
  model                  = car_description (e.g. "Renegade PHEV")
  assembly_date          = car_production_date
  warranty_start_date    = COALESCE(warranty_start_date, claim_warranty_start_date)
  sold_date              = NULL (not available in GSW invoices)
  customer_delivery_date = NULL (not available in GSW invoices)
  state                  = market_description_en (European country name, e.g. "Italy")
"""

from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.vehicle import Vehicle


# ---------------------------------------------------------------------------
# I/O (RID only — path 사용 금지)
# ---------------------------------------------------------------------------

GSW_HARMONIZER_READY_RID = "ri.foundry.main.dataset.15a48b44-7b01-4f2e-82c4-ba93b7bbdff7"

OUTPUT_RID = "ri.foundry.main.dataset.9dafd95a-0b19-488d-870a-4759c197a3cb"


# ---------------------------------------------------------------------------
# Transform
# ---------------------------------------------------------------------------

@transform.using(
    output_dataset=Output(
        OUTPUT_RID,
        checks=Vehicle.checks(),
    ),
    gsw_ready=Input(GSW_HARMONIZER_READY_RID),
)
def compute(
    output_dataset: LightweightOutput,
    gsw_ready: LightweightInput,
):
    df = gsw_ready.polars()

    # -----------------------------------------------------------
    # 1. Prepare vehicle-level columns from invoice data
    #    Each invoice row may have the same VIN repeated,
    #    so we need to deduplicate to 1 row per VIN.
    # -----------------------------------------------------------
    vehicle_cols = df.select(
        # ──────────────────────────────────────────────────────────
        # (a) harmonizer_vin: COALESCE(vin, chassis) from Stage 5
        #     WARNING: ~16% are short chassis (LP######) — NO_VIN
        # ──────────────────────────────────────────────────────────
        pl.col("harmonizer_vin").alias("vin"),

        # ──────────────────────────────────────────────────────────
        # (b) car_production_date → assembly_date + model_year
        # ──────────────────────────────────────────────────────────
        pl.col("car_production_date"),

        # ──────────────────────────────────────────────────────────
        # (c) car_description → model (e.g. "Renegade PHEV")
        #     DT/RU uses bodyModelDesc (e.g. "RAM 1500 LARAMIE CREW CAB 4X4")
        # ──────────────────────────────────────────────────────────
        pl.col("car_description"),

        # ──────────────────────────────────────────────────────────
        # (d) warranty_start_date — two candidates:
        #     - warranty_start_date: vehicle-level (from invoice header)
        #     - claim_warranty_start_date: claim-level (from ticket)
        #     We prefer the vehicle-level value, fallback to claim-level.
        # ──────────────────────────────────────────────────────────
        pl.col("warranty_start_date").alias("warranty_start_date_raw"),
        pl.col("claim_warranty_start_date"),

        # ──────────────────────────────────────────────────────────
        # (e) market_description_en → state
        #     DT/RU: US state (FL, ND, ...)
        #     GSW:   European country (Italy, France, Spain, ...)
        #     Semantically both represent "region/location".
        #
        #     IMPORTANT: Do NOT normalize "GD" or "Importer" variants:
        #       - "Switzerland (GD)" ≠ "Switzerland" (different labor rates)
        #       - "Greece (GD)"      ≠ "Greece"      (different labor rates)
        #       - "Malta (Importer)" and "Brunei (Importer)" = distinct markets
        #     Only fix known source typos where labor rate is identical:
        #       - "Finland (typo)" → "Finland" (same rate 82.00€)
        # ──────────────────────────────────────────────────────────
        pl.col("market_description_en")
          .str.replace("Finland (typo)", "Finland", literal=True),
    )

    # -----------------------------------------------------------
    # 2. Deduplicate to 1 row per VIN
    #    Multiple invoice rows exist per VIN. Take the first
    #    non-null value for each field via group_by aggregation.
    # -----------------------------------------------------------
    deduped = vehicle_cols.group_by("vin").agg(
        pl.col("car_production_date").drop_nulls().first().alias(Vehicle.assembly_date),
        pl.col("car_description").drop_nulls().first().alias(Vehicle.model),
        pl.coalesce(
            pl.col("warranty_start_date_raw").drop_nulls().first(),
            pl.col("claim_warranty_start_date").drop_nulls().first(),
        ).alias(Vehicle.warranty_start_date),
        pl.col("market_description_en").drop_nulls().first().alias(Vehicle.state),
    )

    # -----------------------------------------------------------
    # 3. Derive model_year from assembly_date
    #    car_production_date (Date) → extract year → cast to string
    #    e.g. 2020-05-25 → "2020"
    #    DT/RU gets this from vinModelYear (separate VIN decode field)
    # -----------------------------------------------------------
    deduped = deduped.with_columns(
        pl.col(Vehicle.assembly_date).dt.year().cast(pl.Utf8).alias(Vehicle.model_year),
    )

    # -----------------------------------------------------------
    # 4. Final canonical Vehicle schema
    #    sold_date and customer_delivery_date: NULL
    #    (GSW invoices do not contain this information;
    #     DT/RU's customer_delivery_date is also always null)
    # -----------------------------------------------------------
    result = deduped.select(
        pl.col("vin").alias(Vehicle.vin),
        pl.col(Vehicle.model_year),
        pl.col(Vehicle.model),
        pl.col(Vehicle.assembly_date),
        pl.col(Vehicle.warranty_start_date),
        pl.lit(None).cast(pl.Date).alias(Vehicle.sold_date),
        pl.lit(None).cast(pl.Date).alias(Vehicle.customer_delivery_date),
        pl.col(Vehicle.state),
    )

    output_dataset.write_table(result)
