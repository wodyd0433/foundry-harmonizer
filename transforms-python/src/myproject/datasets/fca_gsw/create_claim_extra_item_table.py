"""
FCA GSW Claim Extra Item — Harmonizer Stage 6
===============================================
Creates ClaimExtraItem schema from GSW_Invoice_Harmonizer_Ready.

Input  : GSW_Invoice_Harmonizer_Ready (73 cols, ri.foundry.main.dataset.15a48b44-...)
Output : FCA GSW Claim Extra Item     (13 cols, ClaimExtraItem.SCHEMA)

Mapping (confirmed 2026-04-06):
  claim_extra_item_pk = harmonizer_claim_pk + "-" + extra_code + "-" + serial_no
                        (DT/RU 패턴: claim_pk + LOP + idx)
  claim_pk            = harmonizer_claim_pk (FK to Warranty Claim)
  vin                 = harmonizer_vin (COALESCE vin/chassis, pre-computed Stage 5)
  customer_id         = customer_id (pre-set in Stage 5 → "FCA")
  extra_code          = "95082701" (fixed: PPU 48V Battery Handling Fee code)
  extra_description   = "Battery Pack Replace; Handling Fee" (fixed)
  extra_cost          = handling_cost (EUR, pre-TF)
  currency_code       = "EUR" (fixed literal)
  exchange_rate_to_usd = currency_eur_usd (EUR→USD rate, pre-computed in Stage 5)
  extra_cost_usd      = handling_cost_usd (EUR×rate, pre-computed in Stage 5)
  paid_date           = accounting_date (accounting settlement date)
  technical_factor    = technical_factor (already ×100 in Stage 5, % scale)
  project             = project (pre-set in Stage 5 → "GSW")

PK collision fix (2026-04-08):
  - 기존: claim_extra_item_pk = harmonizer_claim_pk (claim_pk와 동일 → Labor, Part와 충돌)
  - 수정: claim_extra_item_pk = harmonizer_claim_pk + "-" + extra_code + "-" + serial_no
  - DT/RU 패턴: claim_pk + LOP코드 + 그룹내_일련번호
  - (claim_pk, extra_code) 그룹 내 cum_count로 동적 serial_no 생성
"""

from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.claim_extra_item import ClaimExtraItem


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.761943cd-ff81-460d-bbad-42e9aaac244b",
        checks=ClaimExtraItem.checks(),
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
        # Step 1: extra_code 컬럼 생성 (DT/RU의 LOP에 해당)
        # ──────────────────────────────────────────────────────────────
        .with_columns(
            pl.lit("95082701").alias(ClaimExtraItem.extra_code),
        )
        # ──────────────────────────────────────────────────────────────
        # Step 2: (claim_pk, extra_code) 그룹 내 동적 serial_no
        #   - DT/RU 패턴: cum_count("LOP").over("Vin#", "Claim#", "LOP")
        #   - 같은 extra_code → serial 증가 (1, 2, 3...)
        #   - 다른 extra_code → serial 리셋 (1부터)
        # ──────────────────────────────────────────────────────────────
        .with_columns(
            pl.cum_count(ClaimExtraItem.extra_code)
            .over("harmonizer_claim_pk", ClaimExtraItem.extra_code)
            .alias("_group_idx"),
        )
        .select(
            # ──────────────────────────────────────────────────────────
            # (1) claim_extra_item_pk: DT/RU 패턴 = claim_pk + extra_code + serial_no
            #   DT/RU 예: FCA-{VIN}-{Claim#}-{LOP}-{idx}
            #   GSW  예:  FCA_GSW-{...}_1-95082701-{idx}
            # ──────────────────────────────────────────────────────────
            (
                pl.col("harmonizer_claim_pk")
                + pl.lit("-")
                + pl.col(ClaimExtraItem.extra_code)
                + pl.lit("-")
                + pl.col("_group_idx").cast(pl.Utf8)
            ).alias(ClaimExtraItem.claim_extra_item_pk),
            # ──────────────────────────────────────────────────────────
            # (2) claim_pk: FK to Warranty Claim (변경 없음)
            # ──────────────────────────────────────────────────────────
            pl.col("harmonizer_claim_pk").alias(ClaimExtraItem.claim_pk),
            # ──────────────────────────────────────────────────────────
            # (3) vin
            # ──────────────────────────────────────────────────────────
            pl.col("harmonizer_vin").alias(ClaimExtraItem.vin),
            # ──────────────────────────────────────────────────────────
            # (4) customer_id
            # ──────────────────────────────────────────────────────────
            pl.col("customer_id").alias(ClaimExtraItem.customer_id),
            # ──────────────────────────────────────────────────────────
            # (5) extra_code: already created in Step 1
            # ──────────────────────────────────────────────────────────
            pl.col(ClaimExtraItem.extra_code),
            # ──────────────────────────────────────────────────────────
            # (6) extra_description
            # ──────────────────────────────────────────────────────────
            pl.lit("Battery Pack Replace; Handling Fee").alias(ClaimExtraItem.extra_description),
            # ──────────────────────────────────────────────────────────
            # (7) extra_cost: from handling_cost (EUR, pre-TF)
            # ──────────────────────────────────────────────────────────
            pl.col("handling_cost").alias(ClaimExtraItem.extra_cost),
            # ──────────────────────────────────────────────────────────
            # (8) currency_code
            # ──────────────────────────────────────────────────────────
            pl.lit("EUR").alias(ClaimExtraItem.currency_code),
            # ──────────────────────────────────────────────────────────
            # (9) exchange_rate_to_usd
            # ──────────────────────────────────────────────────────────
            pl.col("currency_eur_usd").alias(ClaimExtraItem.exchange_rate_to_usd),
            # ──────────────────────────────────────────────────────────
            # (10) extra_cost_usd
            # ──────────────────────────────────────────────────────────
            pl.col("handling_cost_usd").alias(ClaimExtraItem.extra_cost_usd),
            # ──────────────────────────────────────────────────────────
            # (11) paid_date
            # ──────────────────────────────────────────────────────────
            pl.col("accounting_date").alias(ClaimExtraItem.paid_date),
            # ──────────────────────────────────────────────────────────
            # (12) technical_factor: Convert from % to decimal (88.46 → 0.8846)
            #      GSW Stage 5: 88.46 (%) → Harmonizer: 0.8846 (decimal)
            # ──────────────────────────────────────────────────────────
            (pl.col("technical_factor") / 100.0).alias(ClaimExtraItem.technical_factor),
            # ──────────────────────────────────────────────────────────
            # (13) project
            # ──────────────────────────────────────────────────────────
            pl.col("project").alias(ClaimExtraItem.project),
            # ──────────────────────────────────────────────────────────
            # (16) source_invoice_id: invoice batch identifier from path
            #      regex extract same as Warranty Claim invoice_id logic
            #      e.g. "LG ES _Batteries HV_May 2026_SV.xlsx" → "May 2026"
            # ──────────────────────────────────────────────────────────
            pl.col("path").cast(pl.Utf8).str.extract(r"_([A-Za-z]+ \d{4})_[^_]*\.xlsx", 1).alias(ClaimExtraItem.source_invoice_id),
            # ──────────────────────────────────────────────────────────
            # (17) source_file_name: original Excel filename
            # ──────────────────────────────────────────────────────────
            pl.col("path").alias(ClaimExtraItem.source_file_name),
        )
        .with_columns(
            # ──────────────────────────────────────────────────────────
            # (14) extra_cost_tf: extra_cost × technical_factor
            # ──────────────────────────────────────────────────────────
            (pl.col(ClaimExtraItem.extra_cost) * pl.col(ClaimExtraItem.technical_factor)).alias(ClaimExtraItem.extra_cost_tf),
            # ──────────────────────────────────────────────────────────
            # (15) extra_cost_usd_tf: extra_cost_usd × technical_factor
            # ──────────────────────────────────────────────────────────
            (pl.col(ClaimExtraItem.extra_cost_usd) * pl.col(ClaimExtraItem.technical_factor)).alias(ClaimExtraItem.extra_cost_usd_tf),
        )
    )

    result = result.with_columns(pl.lit("Pack").alias(ClaimExtraItem.component))
    result = result.select(ClaimExtraItem.SCHEMA.names())

    output_dataset.write_table(result)