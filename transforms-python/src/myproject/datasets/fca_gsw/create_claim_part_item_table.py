"""
FCA GSW Claim Part Item — Harmonizer Stage 6
==============================================
Creates ClaimPartItem schema from GSW_Invoice_Harmonizer_Ready.

Input  : GSW_Invoice_Harmonizer_Ready (73 cols, ri.foundry.main.dataset.15a48b44-...)
Output : FCA GSW Claim Part Item      (14 cols, ClaimPartItem.SCHEMA)

Mapping (confirmed 2026-04-06):
  claim_part_item_pk = harmonizer_claim_pk + "-" + spare_part_number + "-" + serial_no
                       (DT/RU 패턴: claim_pk + part_number + group_idx)
  claim_pk           = harmonizer_claim_pk (FK to Warranty Claim)
  vin                = harmonizer_vin (COALESCE vin/chassis, pre-computed Stage 5)
  customer_id        = customer_id (pre-set in Stage 5 → "FCA")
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

PK collision fix (2026-04-08):
  - 기존: claim_part_item_pk = harmonizer_claim_pk (claim_pk와 동일 → Labor, Extra와 충돌)
  - 수정: DT/RU 패턴 적용 — claim_pk + part_number + serial_no
  - serial_no = cum_count over (claim_pk, part_number) 그룹
    → 같은 part_number: serial 증가, 다른 part_number: serial 리셋
"""

from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.claim_part_item import ClaimPartItem


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Static mapping: Italian → English part descriptions
# GSW invoices are provided in Italian. gcs_parts JOIN is not applicable
# (part number systems are incompatible). New descriptions default to Italian.
# ---------------------------------------------------------------------------
PART_DESCRIPTION_MAP = {
    "BATTERIA TRAZIONE HV": "HV Traction Battery",
    "BATTERIA": "Battery",
}


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.f1d7ca2a-07f3-437e-a4c6-21fa3507721f",
        checks=ClaimPartItem.checks(),
    ),
    gsw_ready=Input("ri.foundry.main.dataset.15a48b44-7b01-4f2e-82c4-ba93b7bbdff7"),
)
def compute(
    output_dataset: LightweightOutput,
    gsw_ready: LightweightInput,
):
    df = gsw_ready.polars()

    result = (
        df
        # ──────────────────────────────────────────────────────────────
        # Step 1: part_number 컬럼 생성 (PK 구성 + 최종 출력 겸용)
        # ──────────────────────────────────────────────────────────────
        .with_columns(
            pl.col("spare_part_number").alias(ClaimPartItem.part_number),
        )
        # ──────────────────────────────────────────────────────────────
        # Step 2: (claim_pk, part_number) 그룹 내 동적 serial_no
        #   DT/RU: cum_count("Failed_Part_#").over("Vin#","Claim#","Failed_Part_#")
        #   GSW:   cum_count(part_number).over(harmonizer_claim_pk, part_number)
        #   → 같은 part_number: serial 증가 (1, 2, 3...)
        #   → 다른 part_number: serial 리셋 (1부터)
        # ──────────────────────────────────────────────────────────────
        .with_columns(
            pl.cum_count(ClaimPartItem.part_number)
            .over("harmonizer_claim_pk", ClaimPartItem.part_number)
            .alias("_group_idx"),
        )
        .select(
            # ──────────────────────────────────────────────────────────
            # (1) claim_part_item_pk: DT/RU 패턴 = claim_pk + part_number + serial_no
            #     DT/RU 예: FCA-{VIN}-{Claim#}-{Failed_Part_#}-{idx}
            #     GSW  예:  FCA_GSW-{...}_1-{spare_part_number}-{idx}
            # ──────────────────────────────────────────────────────────
            (
                pl.col("harmonizer_claim_pk")
                + pl.lit("-")
                + pl.col(ClaimPartItem.part_number)
                + pl.lit("-")
                + pl.col("_group_idx").cast(pl.Utf8)
            ).alias(ClaimPartItem.claim_part_item_pk),
            # ──────────────────────────────────────────────────────────
            # (2) claim_pk: FK to Warranty Claim (변경 없음)
            # ──────────────────────────────────────────────────────────
            pl.col("harmonizer_claim_pk").alias(ClaimPartItem.claim_pk),
            # ──────────────────────────────────────────────────────────
            # (3) vin: COALESCE(vin, chassis) — pre-computed in Stage 5
            # ──────────────────────────────────────────────────────────
            pl.col("harmonizer_vin").alias(ClaimPartItem.vin),
            # ──────────────────────────────────────────────────────────
            # (4) customer_id: pre-set in Stage 5 → "FCA"
            # ──────────────────────────────────────────────────────────
            pl.col("customer_id").alias(ClaimPartItem.customer_id),
            # ──────────────────────────────────────────────────────────
            # (5) part_number: from spare_part_number (20-digit GSW format)
            # ──────────────────────────────────────────────────────────
            pl.col(ClaimPartItem.part_number),
            # ──────────────────────────────────────────────────────────
            # (6) part_description: Italian → English static mapping
            # ──────────────────────────────────────────────────────────
            pl.col("spare_part_description").replace(PART_DESCRIPTION_MAP).alias(ClaimPartItem.part_description),
            # ──────────────────────────────────────────────────────────
            # (7) quantity: from n_of_replacements
            # ──────────────────────────────────────────────────────────
            pl.col("n_of_replacements").alias(ClaimPartItem.quantity),
            # ──────────────────────────────────────────────────────────
            # (8) part_cost: from spare_part_cost (EUR, pre-TF)
            # ──────────────────────────────────────────────────────────
            pl.col("spare_part_cost").alias(ClaimPartItem.part_cost),
            # ──────────────────────────────────────────────────────────
            # (9) currency_code: Fixed "EUR"
            # ──────────────────────────────────────────────────────────
            pl.lit("EUR").alias(ClaimPartItem.currency_code),
            # ──────────────────────────────────────────────────────────
            # (10) exchange_rate_to_usd: from currency_eur_usd (EUR→USD rate)
            # ──────────────────────────────────────────────────────────
            pl.col("currency_eur_usd").alias(ClaimPartItem.exchange_rate_to_usd),
            # ──────────────────────────────────────────────────────────
            # (11) part_cost_usd: from spare_part_cost_usd (EUR×rate)
            # ──────────────────────────────────────────────────────────
            pl.col("spare_part_cost_usd").alias(ClaimPartItem.part_cost_usd),
            # ──────────────────────────────────────────────────────────
            # (12) paid_date: from accounting_date
            # ──────────────────────────────────────────────────────────
            pl.col("accounting_date").alias(ClaimPartItem.paid_date),
            # ──────────────────────────────────────────────────────────
            # (13) technical_factor: Convert from % to decimal (88.46 → 0.8846)
            #      GSW Stage 5: 88.46 (%) → Harmonizer: 0.8846 (decimal)
            # ──────────────────────────────────────────────────────────
            (pl.col("technical_factor") / 100.0).alias(ClaimPartItem.technical_factor),
            # ──────────────────────────────────────────────────────────
            # (14) part_cost_tf: spare_part_cost × technical_factor
            # ──────────────────────────────────────────────────────────
            (pl.col("spare_part_cost") * (pl.col("technical_factor") / 100.0)).alias(ClaimPartItem.part_cost_tf),
            # ──────────────────────────────────────────────────────────
            # (15) part_cost_usd_tf: spare_part_cost_usd × technical_factor
            # ──────────────────────────────────────────────────────────
            (pl.col("spare_part_cost_usd") * (pl.col("technical_factor") / 100.0)).alias(
                ClaimPartItem.part_cost_usd_tf
            ),
            # ──────────────────────────────────────────────────────────
            # (17) project: pre-set in Stage 5 → "GSW"
            # ──────────────────────────────────────────────────────────
            pl.col("project").alias(ClaimPartItem.project),
            # ──────────────────────────────────────────────────────────
            # (18) source_invoice_id: invoice batch identifier from path
            #      regex extract same as Warranty Claim invoice_id logic
            #      e.g. "LG ES _Batteries HV_May 2026_SV.xlsx" → "May 2026"
            # ──────────────────────────────────────────────────────────
            pl.col("path").cast(pl.Utf8).str.extract(r"_([A-Za-z]+ \d{4})_[^_]*\.xlsx", 1).alias(ClaimPartItem.source_invoice_id),
            # ──────────────────────────────────────────────────────────
            # (19) source_file_name: original Excel filename
            # ──────────────────────────────────────────────────────────
            pl.col("path").alias(ClaimPartItem.source_file_name),
        )
    )

    result = result.with_columns(pl.lit("Pack").alias(ClaimPartItem.component))
    result = result.select(ClaimPartItem.SCHEMA.names())

    output_dataset.write_table(result)