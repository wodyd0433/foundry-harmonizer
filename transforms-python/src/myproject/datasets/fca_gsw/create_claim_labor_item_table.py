"""
FCA GSW Claim Labor Item — Harmonizer Stage 6
===============================================
Creates ClaimLaborItem schema from GSW_Invoice_Harmonizer_Ready.

Input  : GSW_Invoice_Harmonizer_Ready (73 cols, ri.foundry.main.dataset.15a48b44-...)
Output : FCA GSW Claim Labor Item     (15 cols, ClaimLaborItem.SCHEMA)

Mapping (confirmed 2026-04-03):
  claim_labor_item_pk  = harmonizer_claim_pk + "-" + labor_code + "-" + serial_no
                         (DT/RU 패턴: claim_pk + LOP + group_idx)
  claim_pk             = harmonizer_claim_pk (FK to Warranty Claim)
  vin                  = harmonizer_vin (COALESCE vin/chassis)
  customer_id          = "FCA" (pre-set in Stage 5)
  labor_code           = "08080701" (fixed: LOP Battery 500V Replace, Time Alw=2.60h)
  labor_description    = "Battery Pack Replace" (fixed)
  labor_hours          = labor_time_h
  labor_cost           = labor_costs (EUR, pre-TF)
  cost_per_hour        = labor_rate_h
  paid_date            = accounting_date (accounting settlement date)
  technical_factor     = technical_factor (already ×100 in Stage 5, % scale)
  project              = "GSW" (pre-set in Stage 5)

PK 설계 (2026-04-08 수정):
  - 기존: claim_labor_item_pk = harmonizer_claim_pk (claim_pk와 동일 → Part/Extra와 충돌)
  - 수정: claim_labor_item_pk = harmonizer_claim_pk + "-" + labor_code + "-" + serial_no
  - DT/RU 패턴: (Vin#, Claim#, LOP) 그룹 내 cum_count → 동일 LOP serial 증가, 다른 LOP serial 리셋
  - GSW 적용: (harmonizer_claim_pk, labor_code) 그룹 내 cum_count → 동일 원리
"""

from transforms.api import LightweightInput, LightweightOutput, transform, Input, Output
import polars as pl
from ...schemas.claim_labor_item import ClaimLaborItem


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.b37c44e9-67a7-40a2-81e9-06f83613b118",
        checks=ClaimLaborItem.checks(),
    ),
    gsw_ready=Input("ri.foundry.main.dataset.15a48b44-7b01-4f2e-82c4-ba93b7bbdff7"),
)
def compute(
    output_dataset: LightweightOutput,
    gsw_ready: LightweightInput,
):
    df = gsw_ready.polars()

    # ──────────────────────────────────────────────────────────────
    # Step 1: labor_code 컬럼 추가 + 그룹 내 serial_no 계산
    #
    # DT/RU 패턴:
    #   pl.cum_count("LOP").over("Vin#", "Claim#", "LOP")
    #   → 동일 (VIN, Claim#, LOP) 그룹 내에서 1, 2, 3... 누적 카운트
    #
    # GSW 적용:
    #   pl.cum_count(labor_code).over(harmonizer_claim_pk, labor_code)
    #   → 동일 (claim_pk, labor_code) 그룹 내에서 1, 2, 3... 누적 카운트
    #   - 같은 LOP → serial 증가 (1, 2, 3...)
    #   - 다른 LOP → serial 리셋 (1부터 다시)
    #   - 현재 GSW는 1:1이므로 항상 1이지만, 1:N 변경 시 자동 대응
    # ──────────────────────────────────────────────────────────────
    df = df.with_columns(
        pl.lit("08080701").alias(ClaimLaborItem.labor_code),
    ).with_columns(
        pl.cum_count(ClaimLaborItem.labor_code)
        .over("harmonizer_claim_pk", ClaimLaborItem.labor_code)
        .alias("_group_idx"),
    )

    result = df.select(
        # ──────────────────────────────────────────────────────────────
        # (1) claim_labor_item_pk: claim_pk + labor_code + serial_no
        #     DT/RU 패턴: {customer_id}-{VIN}-{Claim#}-{LOP}-{idx}
        #     GSW  패턴: {harmonizer_claim_pk}-{labor_code}-{idx}
        #
        #     기존 문제: claim_pk와 동일 → Part/Extra 테이블과 PK 충돌
        #     수정 후:  labor_code + serial_no로 고유화
        #     예: FCA_GSW-LP001334_2020-08-28_1811_1-08080701-1
        # ──────────────────────────────────────────────────────────────
        (
            pl.col("harmonizer_claim_pk")
            + pl.lit("-")
            + pl.col(ClaimLaborItem.labor_code)
            + pl.lit("-")
            + pl.col("_group_idx").cast(pl.Utf8)
        ).alias(ClaimLaborItem.claim_labor_item_pk),
        # ──────────────────────────────────────────────────────────────
        # (2) claim_pk: FK to Warranty Claim (변경 없음)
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
        pl.col(ClaimLaborItem.labor_code),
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
        # (14) technical_factor: Convert from % to decimal (88.46 → 0.8846)
        #      GSW Stage 5: 88.46 (%) → Harmonizer: 0.8846 (decimal)
        #      Matches DT/RU decimal format for downstream multiplication
        # ──────────────────────────────────────────────────────────────
        (pl.col("technical_factor") / 100.0).alias(ClaimLaborItem.technical_factor),
        # ──────────────────────────────────────────────────────────────
        # (15) project: pre-set in Stage 5
        # ──────────────────────────────────────────────────────────────
        pl.col("project").alias(ClaimLaborItem.project),
        # ──────────────────────────────────────────────────────────────
        # (18) source_invoice_id: invoice batch identifier from path
        #      regex extract same as Warranty Claim invoice_id logic
        #      e.g. "LG ES _Batteries HV_May 2026_SV.xlsx" → "May 2026"
        # ──────────────────────────────────────────────────────────────
        pl.col("path").cast(pl.Utf8).str.extract(r"_([A-Za-z]+ \d{4})_[^_]*\.xlsx", 1).alias(ClaimLaborItem.source_invoice_id),
        # ──────────────────────────────────────────────────────────────
        # (19) source_file_name: original Excel filename
        # ──────────────────────────────────────────────────────────────
        pl.col("path").alias(ClaimLaborItem.source_file_name),
    ).with_columns(
        # ──────────────────────────────────────────────────────────────
        # (16) labor_cost_tf: labor_cost × technical_factor
        # ──────────────────────────────────────────────────────────────
        (pl.col(ClaimLaborItem.labor_cost) * pl.col(ClaimLaborItem.technical_factor)).alias(ClaimLaborItem.labor_cost_tf),
        # ──────────────────────────────────────────────────────────────
        # (17) labor_cost_usd_tf: labor_cost_usd × technical_factor
        # ──────────────────────────────────────────────────────────────
        (pl.col(ClaimLaborItem.labor_cost_usd) * pl.col(ClaimLaborItem.technical_factor)).alias(ClaimLaborItem.labor_cost_usd_tf),
    )

    result = result.with_columns(pl.lit("Pack").alias(ClaimLaborItem.component))
    result = result.select(ClaimLaborItem.SCHEMA.names())

    output_dataset.write_table(result)