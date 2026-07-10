"""
Audi Field General Claim Labor Item — Harmonizer
==================================================
Creates ClaimLaborItem schema from Excel Harmonize Ready.

Input  : Audi FG Excel Harmonize Ready (65 cols, ri.foundry.main.dataset.a3fcd965-...)
Output : Audi FG Claim Labor Item      (20 cols, ClaimLaborItem.SCHEMA)

Source : Excel Harmonize Ready (primary, 6,580 rows)
         - All harmonizer_* columns pre-computed in Phase 2
         - Includes JOIN results from PDF Lines, PDF Header, Cover, reference tables

Mapping (confirmed 2026-07-10):
  claim_labor_item_pk  = harmonizer_claim_pk + "-LABOR-" + serial_no
                         (VW uppercase convention + GSW cum_count defense)
  claim_pk             = harmonizer_claim_pk (FK to Warranty Claim)
  vin                  = harmonizer_vin (NULL 3 rows preserved)
  customer_id          = harmonizer_customer_id ("AUDI")
  labor_code           = "labor" (VW/Volvo convention, lowercase)
  labor_description    = NULL (no LOP description in raw data)
  labor_hours          = harmonizer_labor_hours (ze/100 from PDF Lines JOIN)
  labor_cost           = harmonizer_labor_cost (pre-TF, reverse calculated)
  cost_per_hour        = harmonizer_cost_per_hour (labor_cost / labor_hours)
  currency_code        = harmonizer_currency_code ("EUR")
  exchange_rate_to_usd = harmonizer_exchange_rate_to_usd (EUR→USD from PDF Header)
  labor_cost_usd       = harmonizer_labor_cost_usd (pre-TF × rate)
  paid_date            = harmonizer_paid_date (erstelldatum from PDF Header)
  technical_factor     = harmonizer_technical_factor (decimal, 0.33~1.0)
  labor_cost_tf        = harmonizer_labor_cost_tf (post-TF = montage_kosten_eur)
  labor_cost_usd_tf    = harmonizer_labor_cost_usd_tf (post-TF × rate)
  project              = harmonizer_project (from TF Conditions reference table)
  component            = harmonizer_component (from TF Conditions reference table)
  source_invoice_id    = harmonizer_source_invoice_id (COALESCE cover doc_num, b_nr)
  source_file_name     = harmonizer_source_file_name (Excel source filename)

PK design:
  - Pattern: {claim_pk}-LABOR-{serial_no} (VW uppercase + GSW defensive cum_count)
  - Example: AUDI-WAULDAF86RN003793-B845663-2025-07-01-11449-1-LABOR-1
  - labor_code column = "labor" (lowercase), PK literal = "LABOR" (uppercase)
"""

from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.claim_labor_item import ClaimLaborItem


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.004ac027-99ec-49dc-bccd-e5f3f3485c55",
        checks=ClaimLaborItem.checks("Audi FG"),
    ),
    excel_hr=Input("ri.foundry.main.dataset.a3fcd965-4537-48f6-9935-df84f7189ec2"),
)
def compute(
    output_dataset: LightweightOutput,
    excel_hr: LightweightInput,
):
    df = excel_hr.polars()

    # ──────────────────────────────────────────────────────────────
    # Step 1: labor_code + group serial_no (GSW defensive pattern)
    #
    # Audi Excel: 1 row = 1 labor item (always 1:1)
    # cum_count always = 1, but defensive for future 1:N changes
    # ──────────────────────────────────────────────────────────────
    df = df.with_columns(
        pl.lit("labor").alias(ClaimLaborItem.labor_code),
    ).with_columns(
        pl.cum_count(ClaimLaborItem.labor_code)
        .over("harmonizer_claim_pk", ClaimLaborItem.labor_code)
        .alias("_group_idx"),
    )

    result = df.select(
        # (1) claim_labor_item_pk: VW uppercase "LABOR" + GSW serial
        (
            pl.col("harmonizer_claim_pk")
            + pl.lit("-LABOR-")
            + pl.col("_group_idx").cast(pl.Utf8)
        ).alias(ClaimLaborItem.claim_labor_item_pk),
        # (2) claim_pk: FK to Warranty Claim
        pl.col("harmonizer_claim_pk").alias(ClaimLaborItem.claim_pk),
        # (3) vin: NULL 3 rows preserved (NoVIN in claim_pk, vin stays NULL)
        pl.col("harmonizer_vin").alias(ClaimLaborItem.vin),
        # (4) customer_id: "AUDI"
        pl.col("harmonizer_customer_id").alias(ClaimLaborItem.customer_id),
        # (5) labor_code: "labor" (lowercase, VW/Volvo convention)
        pl.col(ClaimLaborItem.labor_code),
        # (6) labor_description: NULL (no LOP description in raw data)
        pl.lit(None).cast(pl.Utf8).alias(ClaimLaborItem.labor_description),
        # (7) labor_hours: ze/100 from PDF Lines JOIN (NULL 51 = JOIN failure)
        pl.col("harmonizer_labor_hours").alias(ClaimLaborItem.labor_hours),
        # (8) labor_cost: pre-TF (montage_kosten_eur / TF, reverse calculated)
        pl.col("harmonizer_labor_cost").alias(ClaimLaborItem.labor_cost),
        # (9) cost_per_hour: labor_cost / labor_hours (NULL 62 = hours NULL/0)
        pl.col("harmonizer_cost_per_hour").alias(ClaimLaborItem.cost_per_hour),
        # (10) currency_code: "EUR"
        pl.col("harmonizer_currency_code").alias(ClaimLaborItem.currency_code),
        # (11) exchange_rate_to_usd: EUR→USD from PDF Header (NULL 31 = KRW/JOIN)
        pl.col("harmonizer_exchange_rate_to_usd").alias(ClaimLaborItem.exchange_rate_to_usd),
        # (12) labor_cost_usd: pre-TF × rate (NULL 31 cascading)
        pl.col("harmonizer_labor_cost_usd").alias(ClaimLaborItem.labor_cost_usd),
        # (13) paid_date: erstelldatum from PDF Header (NULL 0)
        pl.col("harmonizer_paid_date").alias(ClaimLaborItem.paid_date),
        # (14) technical_factor: decimal 0.33~1.0 (NULL 0)
        pl.col("harmonizer_technical_factor").alias(ClaimLaborItem.technical_factor),
        # (15) labor_cost_tf: post-TF = montage_kosten_eur original (NULL 0)
        pl.col("harmonizer_labor_cost_tf").alias(ClaimLaborItem.labor_cost_tf),
        # (16) labor_cost_usd_tf: post-TF × rate (NULL 31 cascading)
        pl.col("harmonizer_labor_cost_usd_tf").alias(ClaimLaborItem.labor_cost_usd_tf),
        # (17) project: from TF Conditions reference table (NULL 9)
        pl.col("harmonizer_project").alias(ClaimLaborItem.project),
        # (18) component: Module/Pack from reference table (NULL 9)
        pl.col("harmonizer_component").alias(ClaimLaborItem.component),
        # (19) source_invoice_id: COALESCE(cover doc_number, b_nr)
        pl.col("harmonizer_source_invoice_id").alias(ClaimLaborItem.source_invoice_id),
        # (20) source_file_name: Excel source filename
        pl.col("harmonizer_source_file_name").alias(ClaimLaborItem.source_file_name),
    )

    output_dataset.write_table(result)
