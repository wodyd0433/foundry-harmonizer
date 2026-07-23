"""
Warranty Claim Contestable Cost

Per-claim contestable cost aggregated from Claim Validation Summary, keyed
uniquely by claim_pk, PLUS a read-only copy of repair-event-level rollup
fields (severity counts, dates, triggered rules, total cost, etc.) from
Repair Event Validation Summary, joined via repair_event_pk.

Why the rollup fields are duplicated here rather than looked up separately:
  A claim-level object set is the only thing that can be sorted/filtered
  server-side by the INVOICE-SCOPED claim_contestable_cost, since that value
  doesn't exist on the repair event (a repair event's claims can be split
  across multiple invoices, and the repair-event-level total does not
  distinguish which invoice a given claim's cost belongs to). Making claims
  the primary browsable unit therefore requires carrying the repair-event
  context (severity counts, dates, etc.) onto each claim so no information
  is lost versus the previous repair-event-centric view.

repair_event_pk is sourced from Warranty Claim (always exactly one row per
claim_pk) rather than from Claim Validation Summary, which has a small
number of known duplicate (repair_event_pk, claim_pk) rows caused by a
separate, already-tracked bug in cross-repair-event claim attribution
(validation rules that flag claims belonging to a different repair event
than the one recorded on the rule's own CVR row). Sourcing from Warranty
Claim avoids that issue entirely for the new rollup fields.

claim_contestable_cost is still summed per claim_pk (rather than passed
through as-is) as a defensive measure against those same duplicate rows in
Claim Validation Summary -- summing is a no-op for the normal case (single
row per claim_pk).
"""

import polars as pl
from ..shared import sanitize_nan
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform


@transform.using(
    output=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Ontology/Warranty Claim Contestable Cost"
    ),
    claim_summary=Input(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Ontology/Validations/Claim Validation Summary"
    ),
    warranty_claim=Input("ri.foundry.main.dataset.2a81761b-38d7-4f71-9a7c-c2a778bc8d9d"),
    re_summary=Input(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Ontology/Validations/Repair Event Validation Summary"
    ),
)
def compute(
    output: LightweightOutput,
    claim_summary: LightweightInput,
    warranty_claim: LightweightInput,
    re_summary: LightweightInput,
) -> None:
    per_claim_contestable = (
        claim_summary.polars()
        .group_by("claim_pk")
        .agg(pl.col("claim_contestable_cost").sum().alias("claim_contestable_cost"))
    )

    wc_df = warranty_claim.polars().select("claim_pk", "repair_event_pk")

    re_df = re_summary.polars().select(
        "repair_event_pk",
        "title",
        "highest_severity",
        "total_cost",
        "total_cost_tf",
        "contestable_cost_ratio",
        "critical_validation_count",
        "warning_validation_count",
        "info_validation_count",
        "passed_validation_count",
        "currency_code",
        pl.col("repair_date").alias("event_date"),
        "triggered_rules",
    )

    result = (
        wc_df.join(per_claim_contestable, on="claim_pk", how="left")
        .join(re_df, on="repair_event_pk", how="left")
        .with_columns(pl.col("claim_contestable_cost").fill_null(0.0))
    )

    output.write_table(sanitize_nan(result))
