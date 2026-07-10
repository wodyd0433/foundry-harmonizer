"""
Audi Field General Vehicle — Harmonizer
=========================================
Creates Vehicle schema from Excel Harmonize Ready + MY Code reference table.

Input  : Audi FG Excel Harmonize Ready (65 cols, ri.foundry.main.dataset.a3fcd965-...)
         MY Conditions reference table (11 rows, ri.foundry.main.dataset.de317e69-...)
Output : Audi FG Vehicle               (9 cols, Vehicle.SCHEMA)

Logic:
  1. Filter out NULL VIN rows (3 rows excluded)
  2. Parse date strings (pro_datum, zu_datum → Date)
  3. Join MY Code table (mj → model_year)
  4. Group by VIN (6,577 rows → 5,117 unique VINs):
     - model_year: first(non_null) from MY Code JOIN
     - model: first(non_null) from typ
     - assembly_date: first(non_null) from pro_datum
     - warranty_start_date: MIN(zu_datum) — earliest registration date
     - sold_date: MIN(zu_datum) — same as warranty_start_date (PAG pattern)
     - project: first(non_null) from harmonizer_project

Mapping (confirmed 2026-07-10):
  vin (PK)               = fahrg_nr (group key, NULL excluded)
  model_year             = mj → MY Code JOIN → Desgnation (e.g., "R" → "2024")
  model                  = typ (Audi platform code, e.g., "4A", "F4", "GE")
  assembly_date          = pro_datum (str.to_date, Produktionsdatum)
  warranty_start_date    = MIN(zu_datum) (earliest Zulassungsdatum per VIN)
  sold_date              = MIN(zu_datum) (= warranty_start_date, PAG pattern)
  customer_delivery_date = NULL (not available)
  customer_id            = "AUDI"
  project                = harmonizer_project (from TF Conditions reference table)

Notes:
  - mj = "_" → no match in MY Code → model_year = NULL (1 code)
  - zu_datum: 97.1% VINs have single value; 2.9% have multiple → MIN = earliest
  - warranty_start_date = sold_date (PAG same pattern: registration = sale = warranty start)
"""

from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.vehicle import Vehicle
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.eb4ddd57-6692-4cfb-9ae4-3ade58c6d589",
        checks=Vehicle.checks("Audi FG"),
    ),
    excel_hr=Input("ri.foundry.main.dataset.a3fcd965-4537-48f6-9935-df84f7189ec2"),
    my_code=Input("ri.foundry.main.dataset.de317e69-12d1-4511-989c-9b246b89daed"),
)
def compute(
    output_dataset: LightweightOutput,
    excel_hr: LightweightInput,
    my_code: LightweightInput,
):
    df = excel_hr.polars()
    my_code_df = my_code.polars()

    # ──────────────────────────────────────────────────────────────
    # Step 1: Filter out NULL VIN rows (3 rows)
    # ──────────────────────────────────────────────────────────────
    df = df.filter(pl.col("harmonizer_vin").is_not_null())

    # ──────────────────────────────────────────────────────────────
    # Step 2: Parse date strings to Date type
    #   pro_datum: "2023-10-09" → Date (YYYY-MM-DD)
    #   zu_datum:  "2024-04-13" → Date (YYYY-MM-DD)
    # ──────────────────────────────────────────────────────────────
    df = df.with_columns(
        pl.col("pro_datum").str.to_date("%Y-%m-%d", strict=False).alias("_assembly_date"),
        pl.col("zu_datum").str.to_date("%Y-%m-%d", strict=False).alias("_warranty_start_date"),
    )

    # ──────────────────────────────────────────────────────────────
    # Step 3: Join MY Code reference table (mj → model_year)
    #   MY Code table: customer=AUDI, MY=mj_code, Desgnation=model_year
    #   mj="_" → no match → model_year = NULL
    # ──────────────────────────────────────────────────────────────
    my_lookup = my_code_df.select(
        pl.col("MY").alias("_mj_code"),
        pl.col("Desgnation").alias("_model_year"),
    )

    df = df.join(my_lookup, left_on="mj", right_on="_mj_code", how="left")

    # ──────────────────────────────────────────────────────────────
    # Step 4: Group by VIN → 1 row per vehicle
    #   - first(non_null): typ, pro_datum, mj(model_year), project
    #   - MIN: zu_datum (earliest = warranty start = sold date)
    # ──────────────────────────────────────────────────────────────
    result = df.group_by("harmonizer_vin").agg(
        pl.col("_model_year").drop_nulls().first().alias(Vehicle.model_year),
        pl.col("typ").drop_nulls().first().alias(Vehicle.model),
        pl.col("_assembly_date").drop_nulls().first().alias(Vehicle.assembly_date),
        pl.col("_warranty_start_date").min().alias(Vehicle.warranty_start_date),
        pl.col("_warranty_start_date").min().alias(Vehicle.sold_date),
        pl.col("harmonizer_project").drop_nulls().first().alias(Vehicle.project),
    )

    # ──────────────────────────────────────────────────────────────
    # Step 5: Add fixed columns and finalize schema
    # ──────────────────────────────────────────────────────────────
    result = result.select(
        pl.col("harmonizer_vin").alias(Vehicle.vin),
        pl.col(Vehicle.model_year),
        pl.col(Vehicle.model),
        pl.col(Vehicle.assembly_date),
        pl.col(Vehicle.warranty_start_date),
        pl.col(Vehicle.sold_date),
        pl.lit(None).cast(pl.Date).alias(Vehicle.customer_delivery_date),
        pl.lit(Customer.AUDI).alias(Vehicle.customer_id),
        pl.col(Vehicle.project),
    )

    output_dataset.write_table(result)
