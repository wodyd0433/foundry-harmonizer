"""
FCA GSW Claim Extra Item — Harmonizer Stage 6
===============================================
Creates ClaimExtraItem schema from GSW_Invoice_Harmonizer_Ready.

Input  : GSW_Invoice_Harmonizer_Ready (73 cols, ri.foundry.main.dataset.15a48b44-...)
Output : FCA GSW Claim Extra Item     (13 cols, ClaimExtraItem.SCHEMA)

Mapping (confirmed 2026-04-06):
  claim_extra_item_pk = harmonizer_claim_pk (GSW is 1:1, one row = one extra item)
  claim_pk            = harmonizer_claim_pk (FK to Warranty Claim)
  vin                 = harmonizer_vin (COALESCE vin/chassis, pre-computed Stage 5)
  customer_id         = customer_id (pre-set in Stage 5 → "FCA_GSW")
  extra_code          = "95082701" (fixed: PPU 48V Battery Handling Fee code)
  extra_description   = "Battery Pack Replace; Handling Fee" (fixed)
  extra_cost          = handling_cost (EUR, pre-TF)
  currency_code       = "EUR" (fixed literal)
  exchange_rate_to_usd = currency_eur_usd (EUR→USD rate, pre-computed in Stage 5)
  extra_cost_usd      = handling_cost_usd (EUR×rate, pre-computed in Stage 5)
  paid_date           = accounting_date (accounting settlement date)
  technical_factor    = technical_factor (already ×100 in Stage 5, % scale)
  project             = project (pre-set in Stage 5 → "GSW")

Notes:
  - Single input, no JOINs required (unlike FCA RU DT which joins lop_details
    and lop_cost_recovery). All required data is pre-computed in Stage 5.
  - FCA RU DT defines Extra Items as LOP rows with zero labor hours.
    GSW has no LOP concept; handling_cost (dealer handling fee for battery
    replacement) is the functional equivalent.
  - extra_code "95082701" selected based on FCA RU DT frequency analysis:
    "Power Pack Unit (PPU) 48V Battery; Handling Fee" (312 cases in RU/DT).
  - handling_cost is separated from spare_part_cost (processed in
    Claim Part Item, Priority 2) for consistent cost decomposition.
  - USD columns (handling_cost_usd, currency_eur_usd) are pre-computed in
    Stage 5 (GSW Invoice Extraction repo) for centralized EUR→USD conversion.
  - 5 rows have null handling_cost / handling_cost_usd (same rows).
"""

from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.claim_extra_item import ClaimExtraItem


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

GSW_HARMONIZER_READY_RID = "ri.foundry.main.dataset.15a48b44-7b01-4f2e-82c4-ba93b7bbdff7"

OUTPUT_RID = "ri.foundry.main.dataset.761943cd-ff81-460d-bbad-42e9aaac244b"


# ---------------------------------------------------------------------------
# Transform
# ---------------------------------------------------------------------------

@transform.using(
    output_dataset=Output(
        OUTPUT_RID,
        checks=ClaimExtraItem.checks(),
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
        # (1) claim_extra_item_pk: Same as claim_pk (GSW 1:1 relationship)
        #     - DT/RU: 1 claim → multiple zero-hour LOPs → needs suffix
        #     - GSW:   1 invoice row = 1 extra item → PK = claim_pk
        # ──────────────────────────────────────────────────────────────
        pl.col("harmonizer_claim_pk").alias(ClaimExtraItem.claim_extra_item_pk),

        # ──────────────────────────────────────────────────────────────
        # (2) claim_pk: FK to Warranty Claim (same value as PK for GSW)
        # ──────────────────────────────────────────────────────────────
        pl.col("harmonizer_claim_pk").alias(ClaimExtraItem.claim_pk),

        # ──────────────────────────────────────────────────────────────
        # (3) vin: COALESCE(vin, chassis) — pre-computed in Stage 5
        #     WARNING: ~16% of rows have short chassis (LP######) instead
        #     of full 17-digit VIN due to NO_VIN match status.
        #     This limits Vehicle table linking for those rows.
        # ──────────────────────────────────────────────────────────────
        pl.col("harmonizer_vin").alias(ClaimExtraItem.vin),

        # ──────────────────────────────────────────────────────────────
        # (4) customer_id: pre-set in Stage 5 → "FCA_GSW"
        # ──────────────────────────────────────────────────────────────
        pl.col("customer_id").alias(ClaimExtraItem.customer_id),

        # ──────────────────────────────────────────────────────────────
        # (5) extra_code: Fixed value "95082701"
        #     - GSW has no LOP concept for handling fees
        #     - "95082701" = Power Pack Unit (PPU) 48V Battery; Handling Fee
        #     - Selected based on FCA RU DT frequency analysis (312 cases)
        #     - Closest match to GSW dealer handling fee for HV battery replace
        # ──────────────────────────────────────────────────────────────
        pl.lit("95082701").alias(ClaimExtraItem.extra_code),

        # ──────────────────────────────────────────────────────────────
        # (6) extra_description: Fixed value
        #     - Aligned with Labor Item description "Battery Pack Replace"
        #     - Appended "; Handling Fee" to match FCA RU DT naming pattern
        # ──────────────────────────────────────────────────────────────
        pl.lit("Battery Pack Replace; Handling Fee").alias(ClaimExtraItem.extra_description),

        # ──────────────────────────────────────────────────────────────
        # (7) extra_cost: from handling_cost (EUR, pre-TF)
        #     - Separated from spare_part_cost (Claim Part Item, Priority 2)
        #     - Consistent with part_cost using spare_part_cost (pre-TF)
        #     - Currency: EUR
        #     - 5 rows have null handling_cost
        # ──────────────────────────────────────────────────────────────
        pl.col("handling_cost").alias(ClaimExtraItem.extra_cost),

        # ──────────────────────────────────────────────────────────────
        # (8) currency_code: Fixed "EUR"
        #     GSW invoices are denominated in EUR.
        # ──────────────────────────────────────────────────────────────
        pl.lit("EUR").alias(ClaimExtraItem.currency_code),

        # ──────────────────────────────────────────────────────────────
        # (9) exchange_rate_to_usd: from currency_eur_usd (EUR→USD rate)
        #     Pre-computed in Stage 5 (GSW Invoice Extraction repo).
        # ──────────────────────────────────────────────────────────────
        pl.col("currency_eur_usd").alias(ClaimExtraItem.exchange_rate_to_usd),

        # ──────────────────────────────────────────────────────────────
        # (10) extra_cost_usd: from handling_cost_usd (EUR×rate)
        #      Pre-computed in Stage 5: handling_cost × currency_eur_usd
        #      - 5 rows have null handling_cost_usd (same as null handling_cost)
        # ──────────────────────────────────────────────────────────────
        pl.col("handling_cost_usd").alias(ClaimExtraItem.extra_cost_usd),

        # ──────────────────────────────────────────────────────────────
        # (11) paid_date: from accounting_date (accounting settlement date)
        #      Same logic as Labor Item and Part Item. 100% non-null.
        # ──────────────────────────────────────────────────────────────
        pl.col("accounting_date").alias(ClaimExtraItem.paid_date),

        # ──────────────────────────────────────────────────────────────
        # (12) technical_factor: already ×100 in Stage 5 (decimal → %)
        #      GSW raw: 0.8846 → Stage 5: 88.46
        #      No JOIN needed (pre-computed, unlike FCA RU DT which joins
        #      lop_cost_recovery on case_number + invoice_date)
        # ──────────────────────────────────────────────────────────────
        pl.col("technical_factor").alias(ClaimExtraItem.technical_factor),

        # ──────────────────────────────────────────────────────────────
        # (13) project: pre-set in Stage 5 → "GSW"
        # ──────────────────────────────────────────────────────────────
        pl.col("project").alias(ClaimExtraItem.project),
    )

    output_dataset.write_table(result)
