"""
Audi Field General Claim Extra Item — Harmonizer
==================================================
Creates ClaimExtraItem schema from PDF Header Harmonize Ready.

Input  : Audi FG PDF Header Harmonize Ready (39 cols, ri.foundry.main.dataset.94f44f50-...)
Output : Audi FG Claim Extra Item           (18 cols, ClaimExtraItem.SCHEMA)

Source : PDF Header Harmonize Ready (85 rows = 85 invoices)
         - Each invoice has exactly 1 freight cost (fracht_amount)
         - Invoice-level cost → NoVIN (no specific vehicle)

Key differences from Labor/Part:
  - Source: PDF Header HR (not Excel HR)
  - VIN: Always "NoVIN" (invoice-level cost)
  - claim_pk: Synthetic (separate from regular claims)
  - TF: Always 1.0 (freight not subject to technical factor discount)
  - exchange_rate: Computed in Harmonizer (not pre-computed in Phase 2)
  - project/component: Literals (Common_Freightcost / Freight)

Mapping (confirmed 2026-07-10):
  claim_extra_item_pk = {claim_pk}-Freight-1
  claim_pk            = "AUDI-NoVIN-" + belastungsvoranzeige + "-" + monat + "-EXTRA-1"
  vin                 = "NoVIN" (invoice-level, no specific vehicle)
  customer_id         = harmonizer_customer_id ("AUDI")
  extra_code          = "Freight"
  extra_description   = "Freight at Goods Receipt"
  extra_cost          = fracht_amount (cast Float64)
  currency_code       = harmonizer_currency_code ("EUR")
  exchange_rate_to_usd = gesamtsumme_converted_amount / gesamtsumme_eur_amount (USD only)
  extra_cost_usd      = extra_cost × exchange_rate
  paid_date           = harmonizer_paid_date (erstelldatum, Date)
  technical_factor    = 1.0 (freight not discounted)
  extra_cost_tf       = extra_cost (TF=1, same value)
  extra_cost_usd_tf   = extra_cost_usd (TF=1, same value)
  project             = "Common_Freightcost" (from TF Conditions reference table)
  component           = "Freight" (from TF Conditions reference table)
  source_invoice_id   = harmonizer_source_invoice_id
  source_file_name    = harmonizer_source_file_name

Exchange rate logic:
  - gesamtsumme_converted_currency = "USD" → converted_amount / eur_amount
  - gesamtsumme_converted_currency = "KRW" (4 rows) → NULL
  - Phase 2 common table fallback needed for KRW cases (tracked as Issue #6)
"""

from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.claim_extra_item import ClaimExtraItem
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.bfbc6d6e-401c-42ef-94d1-4f4453e6b150",
        checks=ClaimExtraItem.checks("Audi FG"),
    ),
    pdf_header_hr=Input("ri.foundry.main.dataset.94f44f50-8ed0-45b4-bc64-019c2bde7f7f"),
)
def compute(
    output_dataset: LightweightOutput,
    pdf_header_hr: LightweightInput,
):
    df = pdf_header_hr.polars()

    # ──────────────────────────────────────────────────────────────
    # Step 1: Compute exchange_rate_to_usd
    # Only for USD conversions; KRW (4 rows) → NULL
    # ──────────────────────────────────────────────────────────────
    df = df.with_columns(
        pl.when(
            (pl.col("gesamtsumme_converted_currency") == "USD")
            & (pl.col("gesamtsumme_eur_amount").cast(pl.Float64) != 0)
        )
        .then(
            pl.col("gesamtsumme_converted_amount").cast(pl.Float64)
            / pl.col("gesamtsumme_eur_amount").cast(pl.Float64)
        )
        .otherwise(None)
        .alias("_exchange_rate_to_usd"),
    )

    # ──────────────────────────────────────────────────────────────
    # Step 2: Compute extra_cost from fracht_amount
    # ──────────────────────────────────────────────────────────────
    df = df.with_columns(
        pl.col("fracht_amount").cast(pl.Float64).alias("_extra_cost"),
    )

    # ──────────────────────────────────────────────────────────────
    # Step 3: Build synthetic claim_pk
    # Pattern: "AUDI-NoVIN-{belastungsvoranzeige}-{monat}-EXTRA-1"
    # (PAG NoVIN precedent for invoice-level costs)
    # ──────────────────────────────────────────────────────────────
    df = df.with_columns(
        (
            pl.lit(Customer.AUDI + "-NoVIN-")
            + pl.col("belastungsvoranzeige")
            + pl.lit("-")
            + pl.col("monat")
            + pl.lit("-EXTRA-1")
        ).alias("_claim_pk"),
    )

    result = df.select(
        # (1) claim_extra_item_pk: {claim_pk}-Freight-1
        (
            pl.col("_claim_pk")
            + pl.lit("-Freight-1")
        ).alias(ClaimExtraItem.claim_extra_item_pk),
        # (2) claim_pk: synthetic NoVIN-based
        pl.col("_claim_pk").alias(ClaimExtraItem.claim_pk),
        # (3) vin: NULL (invoice-level, no specific vehicle)
        #     PAG pattern: claim_pk contains "NoVIN" but vin column itself = NULL
        pl.lit(None).cast(pl.Utf8).alias(ClaimExtraItem.vin),
        # (4) customer_id: "AUDI"
        pl.col("harmonizer_customer_id").alias(ClaimExtraItem.customer_id),
        # (5) extra_code: "Freight" (NOT NULL required by schema check)
        pl.lit("Freight").alias(ClaimExtraItem.extra_code),
        # (6) extra_description: "Freight at Goods Receipt"
        pl.lit("Freight at Goods Receipt").alias(ClaimExtraItem.extra_description),
        # (7) extra_cost: fracht_amount (Float64)
        pl.col("_extra_cost").alias(ClaimExtraItem.extra_cost),
        # (8) currency_code: "EUR"
        pl.col("harmonizer_currency_code").alias(ClaimExtraItem.currency_code),
        # (9) exchange_rate_to_usd: computed (NULL for KRW 4 rows)
        pl.col("_exchange_rate_to_usd").alias(ClaimExtraItem.exchange_rate_to_usd),
        # (10) extra_cost_usd: extra_cost × rate
        (pl.col("_extra_cost") * pl.col("_exchange_rate_to_usd")).alias(ClaimExtraItem.extra_cost_usd),
        # (11) paid_date: erstelldatum (already Date type)
        pl.col("harmonizer_paid_date").alias(ClaimExtraItem.paid_date),
        # (12) technical_factor: 1.0 (freight not discounted)
        pl.lit(1.0).alias(ClaimExtraItem.technical_factor),
        # (13) extra_cost_tf: = extra_cost (TF=1, pre-TF = post-TF)
        pl.col("_extra_cost").alias(ClaimExtraItem.extra_cost_tf),
        # (14) extra_cost_usd_tf: = extra_cost_usd (TF=1)
        (pl.col("_extra_cost") * pl.col("_exchange_rate_to_usd")).alias(ClaimExtraItem.extra_cost_usd_tf),
        # (15) project: "Common_Freightcost" (TF Conditions reference table validated)
        pl.lit("Common_Freightcost").alias(ClaimExtraItem.project),
        # (16) component: "Freight" (TF Conditions reference table validated)
        pl.lit("Freight").alias(ClaimExtraItem.component),
        # (17) source_invoice_id: Cover document_number
        pl.col("harmonizer_source_invoice_id").alias(ClaimExtraItem.source_invoice_id),
        # (18) source_file_name: PDF filename
        pl.col("harmonizer_source_file_name").alias(ClaimExtraItem.source_file_name),
    )

    output_dataset.write_table(result)
