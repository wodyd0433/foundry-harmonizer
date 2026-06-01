"""GM OWT Settlement harmonization (v1).

Unions BOLT and VITM warranty invoice data into a single OWT Settlement dataset.
This backs the OWT Settlement Object Type.

Cost flow: Total_Cost_USD → OWT_Claim_Total → Adjustment → OWT_Adjusted_Claim_Total
Cost sharing: OWT_Adjusted × TF% = Shareable → ÷2 = 50% Supplier Allocation (LG)

- adjustment: 조정분 (0=미반영, negative=차감 반영)
- supplier_allocation_50pct = 0 → 우리 실제 분담금 없음 (이미 해결된 건)
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform


OUTPUT_RID = "ri.foundry.main.dataset.f9b80669-e1fe-44d9-ad0c-8c13a49d4fcc"

# Columns to select from both BOLT and VITM invoice datasets
SELECT_COLS = [
    "Transaction_Id",
    "bill_number",
    "Bill_Status",
    "Bill_Approval_Date",
    "VIN",
    "Model",
    "Model_Year",
    "Repair_Date",
    "Job_Card_Date",
    "Repair_Dealer_Name",
    "Repair_Dealer_Country",
    "Repair_Dealer_State",
    # Cost flow
    "Total_Cost_USD",
    "Part_Cost_USD",
    "Labor_Cost_USD",
    "Admin_Cost_USD",
    "Misc_Cost_USD",
    "Alt_Transportation_Cost_USD",
    "Towing_Cost_USD",
    # OWT billing
    "OWT_Claim_Total",
    "Adjustment",
    "Adjustment_Reason",
    "OWT_Adjusted_Claim_Total",
    # Cost sharing
    "Technical_Factor_pct",
    "Shareable_Amount",
    "50pct_Supplier_Allocation_Amount",
    # Metadata
    "Global_Labor_Code",
    "Global_Labor_Code_Desc",
    "Labor_VPPS",
    "Labor_VPPS_Desc",
    "Transaction_Category",
    "source_file",
]

NUMERIC_COLS = [
    "Total_Cost_USD", "Part_Cost_USD", "Labor_Cost_USD",
    "Admin_Cost_USD", "Misc_Cost_USD", "Alt_Transportation_Cost_USD",
    "Towing_Cost_USD", "OWT_Claim_Total", "Adjustment",
    "OWT_Adjusted_Claim_Total", "Technical_Factor_pct",
    "Shareable_Amount", "50pct_Supplier_Allocation_Amount",
]

RENAME_MAP = {
    "Transaction_Id": "transaction_id",
    "Bill_Status": "bill_status",
    "Bill_Approval_Date": "bill_approval_date",
    "VIN": "vin",
    "Model": "model",
    "Model_Year": "model_year",
    "Repair_Date": "repair_date",
    "Job_Card_Date": "job_card_date",
    "Repair_Dealer_Name": "repair_dealer_name",
    "Repair_Dealer_Country": "repair_dealer_country",
    "Repair_Dealer_State": "repair_dealer_state",
    "Total_Cost_USD": "total_cost_usd",
    "Part_Cost_USD": "part_cost_usd",
    "Labor_Cost_USD": "labor_cost_usd",
    "Admin_Cost_USD": "admin_cost_usd",
    "Misc_Cost_USD": "misc_cost_usd",
    "Alt_Transportation_Cost_USD": "alt_transportation_cost_usd",
    "Towing_Cost_USD": "towing_cost_usd",
    "OWT_Claim_Total": "owt_claim_total",
    "Adjustment": "adjustment",
    "Adjustment_Reason": "adjustment_reason",
    "OWT_Adjusted_Claim_Total": "owt_adjusted_claim_total",
    "Technical_Factor_pct": "technical_factor_pct",
    "Shareable_Amount": "shareable_amount",
    "50pct_Supplier_Allocation_Amount": "supplier_allocation_50pct",
    "Global_Labor_Code": "global_labor_code",
    "Global_Labor_Code_Desc": "global_labor_code_desc",
    "Labor_VPPS": "labor_vpps",
    "Labor_VPPS_Desc": "labor_vpps_desc",
    "Transaction_Category": "transaction_category",
}


@transform.using(
    output_dataset=Output(OUTPUT_RID),
    bolt_invoice=Input("ri.foundry.main.dataset.59379cf6-d8fa-4faf-9bb9-d777d75df815"),
    vitm_invoice=Input("ri.foundry.main.dataset.a8b4f52c-9124-4d65-80e6-f8250d8c3fd7"),
)
def compute(
    output_dataset: LightweightOutput,
    bolt_invoice: LightweightInput,
    vitm_invoice: LightweightInput,
) -> None:
    # ── Load and select columns ───────────────────────────────────────────────
    bolt_cols = [c for c in SELECT_COLS if c in bolt_invoice.polars().columns]
    vitm_cols = [c for c in SELECT_COLS if c in vitm_invoice.polars().columns]

    bolt = bolt_invoice.polars().select(bolt_cols).with_columns(pl.lit("BOLT").alias("project"))
    vitm = vitm_invoice.polars().select(vitm_cols).with_columns(pl.lit("VITM").alias("project"))

    # ── Union (diagonal handles missing columns) ──────────────────────────────
    combined = pl.concat([bolt, vitm], how="diagonal")

    # ── Filter: valid Transaction_Id only ─────────────────────────────────────
    combined = combined.filter(
        pl.col("Transaction_Id").is_not_null() & (pl.col("Transaction_Id") != "")
    )

    # ── Cast numeric columns ──────────────────────────────────────────────────
    for col in NUMERIC_COLS:
        if col in combined.columns:
            combined = combined.with_columns(
                pl.col(col).cast(pl.Float64, strict=False).alias(col)
            )

    # ── Create PK (same format as Warranty Claim) ────────────────────────────
    # claim_pk = "GM-{bill_number}-{Transaction_Id}-General"
    combined = combined.with_columns(
        (
            pl.lit("GM-")
            + pl.col("bill_number")
            + pl.lit("-")
            + pl.col("Transaction_Id")
            + pl.lit("-General")
        ).alias("claim_pk")
    )

    # ── Deduplicate: keep latest bill per claim ───────────────────────────────
    combined = (
        combined
        .sort("bill_number", descending=True)
        .unique(subset=["claim_pk"], keep="first")
    )

    # ── Rename to snake_case ──────────────────────────────────────────────────
    combined = combined.rename({k: v for k, v in RENAME_MAP.items() if k in combined.columns})

    # ── Final column order ────────────────────────────────────────────────────
    final_cols = [
        "claim_pk", "transaction_id", "project",
        "bill_number", "bill_status", "bill_approval_date",
        "vin", "model", "model_year", "repair_date", "job_card_date",
        "repair_dealer_name", "repair_dealer_country", "repair_dealer_state",
        "total_cost_usd", "part_cost_usd", "labor_cost_usd",
        "admin_cost_usd", "misc_cost_usd", "alt_transportation_cost_usd", "towing_cost_usd",
        "owt_claim_total", "adjustment", "adjustment_reason", "owt_adjusted_claim_total",
        "technical_factor_pct", "shareable_amount", "supplier_allocation_50pct",
        "global_labor_code", "global_labor_code_desc", "labor_vpps", "labor_vpps_desc",
        "transaction_category", "source_file",
    ]
    combined = combined.select([c for c in final_cols if c in combined.columns])
    combined = combined.sort("project", "transaction_id")

    output_dataset.write_table(combined)
