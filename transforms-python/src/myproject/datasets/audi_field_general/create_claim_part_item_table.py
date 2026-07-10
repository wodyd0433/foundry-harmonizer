"""
Audi Field General Claim Part Item — Harmonizer
=================================================
Creates ClaimPartItem schema from Excel Harmonize Ready.

Input  : Audi FG Excel Harmonize Ready (65 cols, ri.foundry.main.dataset.a3fcd965-...)
Output : Audi FG Claim Part Item       (19 cols, ClaimPartItem.SCHEMA)

Source : Excel Harmonize Ready (primary, 6,580 rows)
         - All harmonizer_* columns pre-computed in Phase 2
         - part_number = s_teilenummer (구 부품/불량품 = CS P/N)
         - part_description from PDF Lines JOIN (bezeichnung)

Mapping (confirmed 2026-07-10):
  claim_part_item_pk   = harmonizer_claim_pk + "-" + part_number + "-" + serial_no
                         (GSW/DT/RU 패턴: claim_pk + part_number + group_idx)
  claim_pk             = harmonizer_claim_pk (FK to Warranty Claim)
  vin                  = harmonizer_vin (NULL 3 rows preserved)
  customer_id          = harmonizer_customer_id ("AUDI")
  part_number          = harmonizer_part_number (s_teilenummer, 구 부품)
  part_description     = harmonizer_part_description (PDF Lines bezeichnung, NULL 51)
  quantity             = harmonizer_quantity (b_menge, Int64, 97% = 1)
  part_cost            = harmonizer_part_cost (pre-TF, reverse calculated)
  currency_code        = harmonizer_currency_code ("EUR")
  exchange_rate_to_usd = harmonizer_exchange_rate_to_usd (EUR→USD from PDF Header)
  part_cost_usd        = harmonizer_part_cost_usd (pre-TF × rate)
  paid_date            = harmonizer_paid_date (erstelldatum from PDF Header)
  technical_factor     = harmonizer_technical_factor (decimal, 0.33~1.0)
  part_cost_tf         = harmonizer_part_cost_tf (post-TF = material_kosten_eur)
  part_cost_usd_tf     = harmonizer_part_cost_usd_tf (post-TF × rate)
  project              = harmonizer_project (from TF Conditions reference table)
  component            = harmonizer_component (from TF Conditions reference table)
  source_invoice_id    = harmonizer_source_invoice_id (COALESCE cover doc_num, b_nr)
  source_file_name     = harmonizer_source_file_name (Excel source filename)

PK design:
  - Pattern: {claim_pk}-{part_number}-{serial_no} (GSW/DT/RU unified pattern)
  - Example: AUDI-WAULDAF86RN003793-B845663-2025-07-01-11449-1-4N0915105B-1
  - (claim_pk, part_number) 조합 100% 고유 → serial always 1, cum_count defensive
"""

from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.claim_part_item import ClaimPartItem


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.7c0a9d1d-91a7-4e3d-8714-65afcccb8f7c",
        checks=ClaimPartItem.checks("Audi FG"),
    ),
    excel_hr=Input("ri.foundry.main.dataset.a3fcd965-4537-48f6-9935-df84f7189ec2"),
)
def compute(
    output_dataset: LightweightOutput,
    excel_hr: LightweightInput,
):
    df = excel_hr.polars()

    # ──────────────────────────────────────────────────────────────
    # Step 1: part_number + group serial_no (GSW/DT/RU pattern)
    #
    # (claim_pk, part_number) 조합 100% 고유 확인됨 (중복 0건)
    # cum_count always = 1, defensive for future changes
    # ──────────────────────────────────────────────────────────────
    df = df.with_columns(
        pl.col("harmonizer_part_number").alias(ClaimPartItem.part_number),
    ).with_columns(
        pl.cum_count(ClaimPartItem.part_number)
        .over("harmonizer_claim_pk", ClaimPartItem.part_number)
        .alias("_group_idx"),
    )

    result = df.select(
        # (1) claim_part_item_pk: {claim_pk}-{part_number}-{serial}
        (
            pl.col("harmonizer_claim_pk")
            + pl.lit("-")
            + pl.col(ClaimPartItem.part_number)
            + pl.lit("-")
            + pl.col("_group_idx").cast(pl.Utf8)
        ).alias(ClaimPartItem.claim_part_item_pk),
        # (2) claim_pk: FK to Warranty Claim
        pl.col("harmonizer_claim_pk").alias(ClaimPartItem.claim_pk),
        # (3) vin: NULL 3 rows preserved (NoVIN pattern)
        pl.col("harmonizer_vin").alias(ClaimPartItem.vin),
        # (4) customer_id: "AUDI"
        pl.col("harmonizer_customer_id").alias(ClaimPartItem.customer_id),
        # (5) part_number: s_teilenummer (구 부품 = 불량품 = CS P/N)
        pl.col(ClaimPartItem.part_number),
        # (6) part_description: PDF Lines bezeichnung (NULL 51 = JOIN failure)
        pl.col("harmonizer_part_description").alias(ClaimPartItem.part_description),
        # (7) quantity: b_menge (Int64, 97% = 1, max = 8)
        pl.col("harmonizer_quantity").alias(ClaimPartItem.quantity),
        # (8) part_cost: pre-TF (material_kosten_eur / TF, reverse calculated)
        pl.col("harmonizer_part_cost").alias(ClaimPartItem.part_cost),
        # (9) currency_code: "EUR"
        pl.col("harmonizer_currency_code").alias(ClaimPartItem.currency_code),
        # (10) exchange_rate_to_usd: EUR→USD from PDF Header (NULL 31)
        pl.col("harmonizer_exchange_rate_to_usd").alias(ClaimPartItem.exchange_rate_to_usd),
        # (11) part_cost_usd: pre-TF × rate (NULL 31 cascading)
        pl.col("harmonizer_part_cost_usd").alias(ClaimPartItem.part_cost_usd),
        # (12) paid_date: erstelldatum from PDF Header (NULL 0)
        pl.col("harmonizer_paid_date").alias(ClaimPartItem.paid_date),
        # (13) technical_factor: decimal 0.33~1.0 (NULL 0)
        pl.col("harmonizer_technical_factor").alias(ClaimPartItem.technical_factor),
        # (14) part_cost_tf: post-TF = material_kosten_eur original (NULL 0)
        pl.col("harmonizer_part_cost_tf").alias(ClaimPartItem.part_cost_tf),
        # (15) part_cost_usd_tf: post-TF × rate (NULL 31 cascading)
        pl.col("harmonizer_part_cost_usd_tf").alias(ClaimPartItem.part_cost_usd_tf),
        # (16) project: from TF Conditions reference table (NULL 9)
        pl.col("harmonizer_project").alias(ClaimPartItem.project),
        # (17) component: Module/Pack from reference table (NULL 9)
        pl.col("harmonizer_component").alias(ClaimPartItem.component),
        # (18) source_invoice_id: COALESCE(cover doc_number, b_nr)
        pl.col("harmonizer_source_invoice_id").alias(ClaimPartItem.source_invoice_id),
        # (19) source_file_name: Excel source filename
        pl.col("harmonizer_source_file_name").alias(ClaimPartItem.source_file_name),
    )

    output_dataset.write_table(result)
