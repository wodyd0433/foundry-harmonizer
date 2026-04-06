"""
FCA GSW Claim Labor Item — Harmonizer Stage 6
===============================================
Creates ClaimLaborItem schema from GSW_Invoice_Harmonizer_Ready.

Input  : GSW_Invoice_Harmonizer_Ready (73 cols, ri.foundry.main.dataset.15a48b44-...)
Output : FCA GSW Claim Labor Item     (15 cols, ClaimLaborItem.SCHEMA)

Mapping (confirmed 2026-04-03):
  claim_labor_item_pk  = harmonizer_claim_pk (same value, GSW is 1:1)
  claim_pk             = harmonizer_claim_pk (FK to Warranty Claim)
  vin                  = harmonizer_vin (COALESCE vin/chassis)
  customer_id          = "FCA_GWS" (pre-set in Stage 5)
  labor_code           = "08080701" (fixed: LOP Battery 500V Replace, Time Alw=2.60h)
  labor_description    = "Battery Pack Replace" (fixed)
  labor_hours          = labor_time_h
  labor_cost           = labor_costs (EUR, pre-TF)
  cost_per_hour        = labor_rate_h
  paid_date            = accounting_date (accounting settlement date)
  technical_factor     = technical_factor (already ×100 in Stage 5, % scale)
  project              = "GSW" (pre-set in Stage 5)
"""

from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.claim_labor_item import ClaimLaborItem


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

GSW_HARMONIZER_READY_RID = "ri.foundry.main.dataset.15a48b44-7b01-4f2e-82c4-ba93b7bbdff7"

OUTPUT_RID = "ri.foundry.main.dataset.b37c44e9-67a7-40a2-81e9-06f83613b118"


# ---------------------------------------------------------------------------
# Transform
# ---------------------------------------------------------------------------

@transform.using(
    output_dataset=Output(
        OUTPUT_RID,
        checks=ClaimLaborItem.checks(),
    ),
    gsw_ready=Input(GSW_HARMONIZER_READY_RID),
)
def compute(
    output_dataset: LightweightOutput,
    gsw_ready: LightweightInput,
):
    df = gsw_ready.polars()

    result = df.select(
        # ──────────────────────────────────────────────────────────────
        # (1) claim_labor_item_pk: Same as claim_pk (GSW 1:1 relationship)
        #     - DT/RU: 1 claim → multiple LOPs → needs LOP+seq suffix
        #     - GSW:   1 invoice row = 1 labor item → PK = claim_pk
        # ──────────────────────────────────────────────────────────────
        pl.col("harmonizer_claim_pk").alias(ClaimLaborItem.claim_labor_item_pk),

        # ──────────────────────────────────────────────────────────────
        # (2) claim_pk: FK to Warranty Claim (same value as PK for GSW)
        # ──────────────────────────────────────────────────────────────
        pl.col("harmonizer_claim_pk").alias(ClaimLaborItem.claim_pk),

        # ──────────────────────────────────────────────────────────────
        # (3) vin: COALESCE(vin, chassis) — pre-computed in Stage 5
        #     WARNING: ~16% of rows have short chassis (LP######) instead
        #     of full 17-digit VIN due to NO_VIN match status.
        #     This limits Vehicle table linking for those rows.
        # ──────────────────────────────────────────────────────────────
        pl.col("harmonizer_vin").alias(ClaimLaborItem.vin),

        # ──────────────────────────────────────────────────────────────
        # (4) customer_id: pre-set in Stage 5
        # ──────────────────────────────────────────────────────────────
        pl.col("customer_id").alias(ClaimLaborItem.customer_id),

        # ──────────────────────────────────────────────────────────────
        # (5) labor_code: Fixed value "08080701"
        #     - GSW warranty_code (97% WB0) is not equivalent to DT/RU LOP
        #     - LOP 08080701 = Battery, 500 Volt; HEV PHEV Replace
        #     - Time Alw = 2.60h matches GSW labor_time_h = 2.60h
        #     - Determined by FDE guidance + GCS LOP Inquiry cross-validation
        # ──────────────────────────────────────────────────────────────
        pl.lit("08080701").alias(ClaimLaborItem.labor_code),

        # ──────────────────────────────────────────────────────────────
        # (6) labor_description: Fixed value
        # ──────────────────────────────────────────────────────────────
        pl.lit("Battery Pack Replace").alias(ClaimLaborItem.labor_description),

        # ──────────────────────────────────────────────────────────────
        # (7) labor_hours: from labor_time_h (Invoice)
        # ──────────────────────────────────────────────────────────────
        pl.col("labor_time_h").alias(ClaimLaborItem.labor_hours),

        # ──────────────────────────────────────────────────────────────
        # (8) labor_cost: from labor_costs (Invoice, EUR, pre-TF)
        #     NOTE: Currency is EUR (DT/RU uses USD).
        #     Currency unification to be discussed with FDE.
        # ──────────────────────────────────────────────────────────────
        pl.col("labor_costs").alias(ClaimLaborItem.labor_cost),

        # ──────────────────────────────────────────────────────────────
        # (9) cost_per_hour: from labor_rate_h (Invoice, EUR/h)
        #     Verified: labor_costs / labor_time_h ≈ labor_rate_h
        # ──────────────────────────────────────────────────────────────
        pl.col("labor_rate_h").alias(ClaimLaborItem.cost_per_hour),

        # ──────────────────────────────────────────────────────────────
        # (10) currency_code: Fixed "EUR"
        #      GSW invoices are denominated in EUR.
        # ──────────────────────────────────────────────────────────────
        pl.lit("EUR").alias(ClaimLaborItem.currency_code),

        # ──────────────────────────────────────────────────────────────
        # (11) exchange_rate_to_usd: from currency_eur_usd (EUR→USD rate)
        #      Pre-computed in Stage 5 (GSW Invoice Extraction repo).
        # ──────────────────────────────────────────────────────────────
        pl.col("currency_eur_usd").alias(ClaimLaborItem.exchange_rate_to_usd),

        # ──────────────────────────────────────────────────────────────
        # (12) labor_cost_usd: from labor_costs_usd (EUR×rate)
        #      Pre-computed in Stage 5: labor_costs × currency_eur_usd
        # ──────────────────────────────────────────────────────────────
        pl.col("labor_costs_usd").alias(ClaimLaborItem.labor_cost_usd),

        # ──────────────────────────────────────────────────────────────
        # (13) paid_date: from accounting_date (accounting settlement date)
        #      - 100% non-null
        #      - Same month or +1 month from issue_date
        #      - Closest to DT/RU Claim_Paid_Date/Chargeback_Date meaning
        # ──────────────────────────────────────────────────────────────
        pl.col("accounting_date").alias(ClaimLaborItem.paid_date),

        # ──────────────────────────────────────────────────────────────
        # (14) technical_factor: already ×100 in Stage 5 (decimal → %)
        #      GSW raw: 0.8846 → Stage 5: 88.46 (DT/RU range: 46.3~100)
        # ──────────────────────────────────────────────────────────────
        pl.col("technical_factor").alias(ClaimLaborItem.technical_factor),

        # ──────────────────────────────────────────────────────────────
        # (15) project: pre-set in Stage 5
        # ──────────────────────────────────────────────────────────────
        pl.col("project").alias(ClaimLaborItem.project),
    )

    output_dataset.write_table(result)
