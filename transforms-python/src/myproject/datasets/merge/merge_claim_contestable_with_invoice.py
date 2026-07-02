"""
Claim Contestable with Invoice

Joins the Claim Validation Summary (exact per-claim contestable cost and
highest_severity, computed directly from the MECE contestable pipeline)
with Invoice Claim Link, Warranty Claim, and Invoice to produce a flat
backtesting table.

One row per warranty claim. Contains everything needed to:
  - Verify per-claim contestable against invoice-level aggregates
  - Backtest the invoice-centric cost summary computation
  - Audit which claims contribute to which invoices at which severity

Columns
-------
  invoice_pk              -- invoice this claim belongs to
  customer_id             -- customer identifier (e.g. HKMC, PSA, FCA...)
  project                 -- project code (e.g. E63F, not_lges_product)
  invoice_date            -- billing date of the linked invoice
  claim_pk                -- warranty claim PK
  repair_event_pk         -- parent repair event PK
  highest_severity        -- critical / warning / info / pass (from CVR)
  total_cost_tf           -- claim TF-adjusted cost (original currency)
  claim_contestable_cost  -- exact MECE contestable cost for this claim
                             (negative = POC owes back)
"""

import polars as pl
from ..shared import sanitize_nan
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform


@transform.using(
    output=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Ontology/Claim Contestable with Invoice"
    ),
    claim_summary=Input(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Ontology/Validations/Claim Validation Summary"
    ),
    link=Input("ri.foundry.main.dataset.1c85ab39-8b01-43b5-9f29-6c52eb2e645e"),
    warranty_claim=Input("ri.foundry.main.dataset.2a81761b-38d7-4f71-9a7c-c2a778bc8d9d"),
    invoice=Input("ri.foundry.main.dataset.6da62128-0253-4c98-908b-64df7014d9e9"),
)
def compute(
    output: LightweightOutput,
    claim_summary: LightweightInput,
    link: LightweightInput,
    warranty_claim: LightweightInput,
    invoice: LightweightInput,
) -> None:
    summary_df = claim_summary.polars()
    link_df    = link.polars().filter(pl.col("invoice_pk").is_not_null())
    wc_df      = warranty_claim.polars().select("claim_pk", "total_cost_tf")
    inv_df     = invoice.polars().select("invoice_pk", "customer_id", "project", "invoice_date")

    result = (
        summary_df
        .join(link_df.select("invoice_pk", "claim_pk"), on="claim_pk", how="left")
        .join(wc_df,  on="claim_pk",  how="left")
        .join(inv_df, on="invoice_pk", how="left")
        .select([
            "invoice_pk",
            "customer_id",
            "project",
            "invoice_date",
            "claim_pk",
            "repair_event_pk",
            "highest_severity",
            "total_cost_tf",
            "claim_contestable_cost",
        ])
    )

    output.write_table(sanitize_nan(result))
