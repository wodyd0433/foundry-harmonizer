"""
FCA GSW Claim Part Item — Harmonizer Stage 6
==============================================
Creates ClaimPartItem schema from GSW_Invoice_Harmonizer_Ready.

Input  : GSW_Invoice_Harmonizer_Ready (73 cols, ri.foundry.main.dataset.15a48b44-...)
Output : FCA GSW Claim Part Item      (14 cols, ClaimPartItem.SCHEMA)

Mapping (confirmed 2026-04-06):
  claim_part_item_pk = harmonizer_claim_pk (GSW is 1:1, one row = one part item)
  claim_pk           = harmonizer_claim_pk (FK to Warranty Claim)
  vin                = harmonizer_vin (COALESCE vin/chassis, pre-computed Stage 5)
  customer_id        = customer_id (pre-set in Stage 5 → "FCA_GSW")
  part_number        = spare_part_number (20-digit GSW part number)
  part_description   = spare_part_description (Italian → English static mapping)
  quantity           = n_of_replacements (always 1 in current data)
  part_cost          = spare_part_cost (EUR, pre-TF)
  paid_date          = accounting_date (accounting settlement date)
  technical_factor   = technical_factor (already ×100 in Stage 5, % scale)
  project            = project (pre-set in Stage 5 → "GSW")

Notes:
  - Single input, no JOINs required (unlike FCA RU DT which joins gcs_parts
    and lop_cost_recovery). All required data is pre-computed in Stage 5.
  - GSW part numbers (20-digit) are incompatible with gcs_parts lookup table
    (FCA eSupplyConnect 8-digit format); description mapped via static dict.
  - handling_cost exists as a separate column → to be processed in
    Claim Extra Item (Priority 3).
  - Currency is EUR (FCA RU DT uses USD); unification to be discussed with FDE.
"""

from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.claim_part_item import ClaimPartItem


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

GSW_HARMONIZER_READY_RID = "ri.foundry.main.dataset.15a48b44-7b01-4f2e-82c4-ba93b7bbdff7"

OUTPUT_RID = "ri.foundry.main.dataset.f1d7ca2a-07f3-437e-a4c6-21fa3507721f"

# ---------------------------------------------------------------------------
# Static mapping: Italian → English part descriptions
# GSW invoices are provided in Italian. gcs_parts JOIN is not applicable
# (part number systems are incompatible). New descriptions default to Italian.
# ---------------------------------------------------------------------------
PART_DESCRIPTION_MAP = {
    "BATTERIA TRAZIONE HV": "HV Traction Battery",
    "BATTERIA": "Battery",
}


# ---------------------------------------------------------------------------
# Transform
# ---------------------------------------------------------------------------

@transform.using(
    output_dataset=Output(
        OUTPUT_RID,
        checks=ClaimPartItem.checks(),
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
        # (1) claim_part_item_pk: Same as claim_pk (GSW 1:1 relationship)
        #     - DT/RU: 1 claim → multiple parts → needs part#+seq suffix
        #     - GSW:   1 invoice row = 1 part item → PK = claim_pk
        # ──────────────────────────────────────────────────────────────
        pl.col("harmonizer_claim_pk").alias(ClaimPartItem.claim_part_item_pk),

        # ──────────────────────────────────────────────────────────────
        # (2) claim_pk: FK to Warranty Claim (same value as PK for GSW)
        # ──────────────────────────────────────────────────────────────
        pl.col("harmonizer_claim_pk").alias(ClaimPartItem.claim_pk),

        # ──────────────────────────────────────────────────────────────
        # (3) vin: COALESCE(vin, chassis) — pre-computed in Stage 5
        #     WARNING: ~16% of rows have short chassis (LP######) instead
        #     of full 17-digit VIN due to NO_VIN match status.
        #     This limits Vehicle table linking for those rows.
        # ──────────────────────────────────────────────────────────────
        pl.col("harmonizer_vin").alias(ClaimPartItem.vin),

        # ──────────────────────────────────────────────────────────────
        # (4) customer_id: pre-set in Stage 5 → "FCA_GSW"
        # ──────────────────────────────────────────────────────────────
        pl.col("customer_id").alias(ClaimPartItem.customer_id),

        # ──────────────────────────────────────────────────────────────
        # (5) part_number: from spare_part_number (20-digit GSW format)
        #     Different format from FCA RU DT (8-digit eSupplyConnect),
        #     but direct mapping is sufficient.
        # ──────────────────────────────────────────────────────────────
        pl.col("spare_part_number").alias(ClaimPartItem.part_number),

        # ──────────────────────────────────────────────────────────────
        # (6) part_description: Italian → English static mapping
        #     GSW invoices are in Italian; gcs_parts JOIN not applicable
        #     (incompatible part number systems).
        #     Known mappings:
        #       "BATTERIA TRAZIONE HV" → "HV Traction Battery" (971 rows)
        #       "BATTERIA"             → "Battery"             (  3 rows)
        #     Values not in map are kept as-is (Italian original).
        # ──────────────────────────────────────────────────────────────
        pl.col("spare_part_description")
            .replace(PART_DESCRIPTION_MAP)
            .alias(ClaimPartItem.part_description),

        # ──────────────────────────────────────────────────────────────
        # (7) quantity: from n_of_replacements
        #     Always 1 in current data (1 battery per invoice).
        # ──────────────────────────────────────────────────────────────
        pl.col("n_of_replacements").alias(ClaimPartItem.quantity),

        # ──────────────────────────────────────────────────────────────
        # (8) part_cost: from spare_part_cost (EUR, pre-TF)
        #     - Consistent with Labor Item using labor_costs (pre-TF)
        #     - handling_cost exists separately → Claim Extra Item (Priority 3)
        #     - Currency: EUR (FCA RU DT uses USD)
        #       → Currency unification to be discussed with FDE
        #     - 5 rows have null spare_part_cost
        # ──────────────────────────────────────────────────────────────
        pl.col("spare_part_cost").alias(ClaimPartItem.part_cost),

        # ──────────────────────────────────────────────────────────────
        # (9) currency_code: Fixed "EUR"
        #     GSW invoices are denominated in EUR.
        # ──────────────────────────────────────────────────────────────
        pl.lit("EUR").alias(ClaimPartItem.currency_code),

        # ──────────────────────────────────────────────────────────────
        # (10) exchange_rate_to_usd: from currency_eur_usd (EUR→USD rate)
        #      Pre-computed in Stage 5 (GSW Invoice Extraction repo).
        # ──────────────────────────────────────────────────────────────
        pl.col("currency_eur_usd").alias(ClaimPartItem.exchange_rate_to_usd),

        # ──────────────────────────────────────────────────────────────
        # (11) part_cost_usd: from spare_part_cost_usd (EUR×rate)
        #      Pre-computed in Stage 5: spare_part_cost × currency_eur_usd
        #      - 5 rows have null spare_part_cost_usd (same as null spare_part_cost)
        # ──────────────────────────────────────────────────────────────
        pl.col("spare_part_cost_usd").alias(ClaimPartItem.part_cost_usd),

        # ──────────────────────────────────────────────────────────────
        # (12) paid_date: from accounting_date (accounting settlement date)
        #      Same logic as Labor Item. 100% non-null.
        # ──────────────────────────────────────────────────────────────
        pl.col("accounting_date").alias(ClaimPartItem.paid_date),

        # ──────────────────────────────────────────────────────────────
        # (13) technical_factor: already ×100 in Stage 5 (decimal → %)
        #      GSW raw: 0.8846 → Stage 5: 88.46
        #      No JOIN needed (pre-computed, unlike FCA RU DT which joins
        #      lop_cost_recovery on case_number + invoice_date)
        # ──────────────────────────────────────────────────────────────
        pl.col("technical_factor").alias(ClaimPartItem.technical_factor),

        # ──────────────────────────────────────────────────────────────
        # (14) project: pre-set in Stage 5 → "GSW"
        # ──────────────────────────────────────────────────────────────
        pl.col("project").alias(ClaimPartItem.project),
    )

    output_dataset.write_table(result)
