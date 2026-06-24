"""
FCA GSW Vehicle — Harmonizer Stage 6
======================================
Creates Vehicle schema from two sources:
  1) GSW Vehicle Info Integrated  (primary — eSupplyConnect ticket-level data)
  2) GSW_Invoice_Harmonizer_Ready (supplement — invoice data for VINs not in source 1)

Input  : GSW Vehicle Info Integrated       (ri.foundry.main.dataset.6eeafd82-...)
         GSW_Invoice_Harmonizer_Ready      (ri.foundry.main.dataset.15a48b44-...)
Output : FCA GSW Vehicle                   (7 cols, Vehicle.SCHEMA)

Data priority:
  - Vehicle Info Integrated is used first (richer eSupplyConnect data).
  - Invoice rows are appended only for VINs NOT present in Vehicle Info Integrated.

Key differences from FCA DT/RU Vehicle:
  - DT/RU: 2 separate sources (VIN Details + Vehicle DB) → dedup → full JOIN
  - GSW:   Two sources merged → group_by(vin) → dedup
  - ~16% of Invoice VINs are short chassis (LP######) due to NO_VIN match status
  - model_year is derived from assembly_date (not available directly)
  - sold_date and customer_delivery_date are not available in GSW

Mapping:
  vin                    = vin (Vehicle Info) / harmonizer_vin (Invoice)
  model_year             = YEAR(assembly_date) as string
  model                  = car_description (Invoice) for all VINs — invoice raw data priority
  assembly_date          = Production_date (Vehicle Info) / car_production_date (Invoice)
  warranty_start_date    = warranty_start_date (Vehicle Info) / COALESCE(warranty_start_date, claim_warranty_start_date) (Invoice)
  sold_date              = NULL (not available)
  customer_delivery_date = NULL (not available)
"""

from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.vehicle import Vehicle
from ...schemas.customer import Customer


# ---------------------------------------------------------------------------
# I/O (RID only — path 사용 금지)
# ---------------------------------------------------------------------------


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.9dafd95a-0b19-488d-870a-4759c197a3cb",
        checks=Vehicle.checks(),
    ),
    vehicle_info=Input("ri.foundry.main.dataset.6eeafd82-b800-4512-99cf-3060411274c2"),
    gsw_ready=Input("ri.foundry.main.dataset.15a48b44-7b01-4f2e-82c4-ba93b7bbdff7"),
)
def compute(
    output_dataset: LightweightOutput,
    vehicle_info: LightweightInput,
    gsw_ready: LightweightInput,
):
    # ===================================================================
    # Source 1: GSW Vehicle Info Integrated (primary)
    # ===================================================================
    vi_df = vehicle_info.polars()

    # Production_date / warranty_start_date may arrive as Date or epoch millis
    # depending on runtime. Normalise to Date.
    for col_name in ("Production_date", "warranty_start_date"):
        src_dtype = vi_df.schema[col_name]
        if src_dtype != pl.Date:
            if isinstance(src_dtype, pl.Datetime):
                vi_df = vi_df.with_columns(pl.col(col_name).cast(pl.Date))
            else:
                vi_df = vi_df.with_columns(
                    pl.col(col_name).cast(pl.Int64).cast(pl.Datetime("ms")).cast(pl.Date).alias(col_name)
                )

    # -----------------------------------------------------------
    # Deduplicate to 1 row per VIN
    #    Multiple tickets per VIN possible in Vehicle Info Integrated.
    #    Take the first non-null value for each field via group_by aggregation.
    # -----------------------------------------------------------
    vi_vehicles = vi_df.group_by("vin").agg(
        pl.col("Production_date").drop_nulls().first().alias(Vehicle.assembly_date),
        pl.col("warranty_start_date").drop_nulls().first().alias(Vehicle.warranty_start_date),
        pl.col("vehicle_name").drop_nulls().first().alias("vehicle_name_fallback"),
    )

    # ===================================================================
    # Source 2: GSW_Invoice_Harmonizer_Ready (supplement)
    #   Only VINs NOT already in Vehicle Info Integrated are used.
    # ===================================================================
    inv_df = gsw_ready.polars()

    # -----------------------------------------------------------
    # Source 1 model: car_description from invoice (invoice raw data 성격 유지)
    #   vehicle_name 대신 invoice의 car_description을 사용하여
    #   모든 VIN의 model 값을 invoice 원시 데이터 기준으로 통일
    # -----------------------------------------------------------
    inv_car_desc = (
        inv_df.select(pl.col("harmonizer_vin").alias("vin"), pl.col("car_description"))
        .group_by("vin")
        .agg(pl.col("car_description").drop_nulls().first().alias(Vehicle.model))
    )
    vi_vehicles = vi_vehicles.join(inv_car_desc, on="vin", how="left").select(
        "vin",
        pl.col(Vehicle.assembly_date),
        pl.coalesce(pl.col(Vehicle.model), pl.col("vehicle_name_fallback")).alias(Vehicle.model),
        pl.col(Vehicle.warranty_start_date),
    )

    vi_vins = vi_vehicles.select("vin").unique()

    # -----------------------------------------------------------
    # Filter invoice data to exclude VINs already in Vehicle Info
    # -----------------------------------------------------------
    inv_only = inv_df.select(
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
    ).join(vi_vins, on="vin", how="anti")

    # -----------------------------------------------------------
    # Deduplicate invoice data to 1 row per VIN
    #    Multiple invoice rows exist per VIN. Take the first
    #    non-null value for each field via group_by aggregation.
    # -----------------------------------------------------------
    inv_vehicles = inv_only.group_by("vin").agg(
        pl.col("car_production_date").drop_nulls().first().alias(Vehicle.assembly_date),
        pl.col("car_description").drop_nulls().first().alias(Vehicle.model),
        pl.coalesce(
            pl.col("warranty_start_date_raw").drop_nulls().first(),
            pl.col("claim_warranty_start_date").drop_nulls().first(),
        ).alias(Vehicle.warranty_start_date),
    )

    # ===================================================================
    # Combine: Vehicle Info first, then Invoice-only supplement
    # ===================================================================
    combined = pl.concat([vi_vehicles, inv_vehicles], how="vertical")

    # -----------------------------------------------------------
    # Derive model_year from assembly_date
    #    assembly_date (Date) → extract year → cast to string
    #    e.g. 2020-05-25 → "2020"
    #    DT/RU gets this from vinModelYear (separate VIN decode field)
    # -----------------------------------------------------------
    combined = combined.with_columns(
        pl.col(Vehicle.assembly_date).dt.year().cast(pl.Utf8).alias(Vehicle.model_year),
    )

    # -----------------------------------------------------------
    # Final canonical Vehicle schema
    #    sold_date and customer_delivery_date: NULL
    #    (GSW invoices do not contain this information;
    #     DT/RU's customer_delivery_date is also always null)
    # -----------------------------------------------------------
    result = combined.select(
        pl.col("vin").alias(Vehicle.vin),
        pl.col(Vehicle.model_year),
        pl.col(Vehicle.model),
        pl.col(Vehicle.assembly_date),
        pl.col(Vehicle.warranty_start_date),
        pl.lit(None).cast(pl.Date).alias(Vehicle.sold_date),
        pl.lit(None).cast(pl.Date).alias(Vehicle.customer_delivery_date),
        pl.lit(Customer.FCA).alias(Vehicle.customer_id),
        pl.lit(None).cast(pl.Utf8).alias(Vehicle.project),
    )

    output_dataset.write_table(result)
