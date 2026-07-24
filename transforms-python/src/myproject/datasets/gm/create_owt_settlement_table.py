"""GM OWT Settlement harmonization (v3).

Unions BOLT and VITM warranty invoice data into a single OWT Settlement dataset.
This backs the OWT Settlement Object Type, linked 1:1 to Warranty Claim via claim_pk.

Cost flow: total_cost_usd → owt_claim_total → adjustment → owt_adjusted_claim_total
Cost sharing: owt_adjusted × TF% = shareable → ÷2 = 50% Supplier Allocation (LG)

- adjustment: 조정분 (0=미반영, negative=차감 반영)
- supplier_allocation_50pct = 0 → 우리 실제 분담금 없음 (이미 해결된 건)

v2: Removed duplicate columns available via Warranty Claim link (vin, model, dealer,
    individual cost breakdowns, labor codes, etc.). Kept only OWT-specific fields.
v3: Fixed column name casing to match upstream lowercase schema.
    Changed claim_pk to use transaction_number instead of transaction_id.
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform


OUTPUT_RID = "ri.foundry.main.dataset.f9b80669-e1fe-44d9-ad0c-8c13a49d4fcc"

# Columns to select from both BOLT and VITM invoice datasets
SELECT_COLS = [
    "transaction_id",
    "transaction_number",
    "invoice_id",
    "bill_status",
    "bill_approval_date",
    "adjustment_reason",
    # Cost flow
    "total_cost_usd",
    "owt_claim_total",
    "adjustment",
    "owt_adjusted_claim_total",
    # Cost sharing
    "technical_factor_pct",
    "shareable_amount",
    "supplier_allocation_amount_50pct",
]

NUMERIC_COLS = [
    "total_cost_usd", "owt_claim_total", "adjustment",
    "owt_adjusted_claim_total", "technical_factor_pct",
    "shareable_amount", "supplier_allocation_amount_50pct",
]

RENAME_MAP = {
    "supplier_allocation_amount_50pct": "supplier_allocation_50pct",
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

    # ── Replace invoice_id 999999 → 299000 (placeholder statement invoice) ───
    combined = combined.with_columns(
        pl.when(pl.col("invoice_id") == "999999")
        .then(pl.lit("299000"))
        .otherwise(pl.col("invoice_id"))
        .alias("invoice_id")
    )

    # ── Filter: valid transaction_id only ─────────────────────────────────────
    combined = combined.filter(
        pl.col("transaction_id").is_not_null() & (pl.col("transaction_id") != "")
    )

    # ── Cast numeric columns ──────────────────────────────────────────────────
    for col in NUMERIC_COLS:
        if col in combined.columns:
            combined = combined.with_columns(
                pl.col(col).cast(pl.Float64, strict=False).alias(col)
            )

    # ── Create PK (same format as Warranty Claim) ────────────────────────────
    # claim_pk = "GM-{invoice_id}-{transaction_number}-General"
    combined = combined.with_columns(
        (
            pl.lit("GM-")
            + pl.col("invoice_id")
            + pl.lit("-")
            + pl.col("transaction_number").cast(pl.Int64).cast(pl.Utf8)
            + pl.lit("-General")
        ).alias("claim_pk")
    )

    # ── Deduplicate: keep latest bill per claim ───────────────────────────────
    combined = (
        combined
        .sort("invoice_id", descending=True)
        .unique(subset=["claim_pk"], keep="first")
    )

    # ── Rename ────────────────────────────────────────────────────────────────
    combined = combined.rename({k: v for k, v in RENAME_MAP.items() if k in combined.columns})

    # ── Final column order ────────────────────────────────────────────────────
    final_cols = [
        "claim_pk", "transaction_id", "project",
        "invoice_id", "bill_status", "bill_approval_date",
        "adjustment_reason",
        "total_cost_usd", "owt_claim_total", "adjustment",
        "owt_adjusted_claim_total", "technical_factor_pct",
        "shareable_amount", "supplier_allocation_50pct",
    ]
    combined = combined.select([c for c in final_cols if c in combined.columns])
    combined = combined.sort("project", "transaction_id")

    output_dataset.write_table(combined)
