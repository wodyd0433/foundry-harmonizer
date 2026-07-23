"""
Warranty Claim Contestable Cost

Per-claim contestable cost aggregated from Claim Validation Summary, keyed
uniquely by claim_pk. Backs a `claimContestableCost` property on the Warranty
Claim object type so that applications can compute contestable totals scoped
to an arbitrary subset of claims -- e.g. only the claims linked to a single
invoice -- rather than relying on the Repair-Event-level aggregate, which
does not distinguish which invoice a claim's cost belongs to when a repair
event's claims are split across multiple invoices.

claim_pk is summed (rather than passed through as-is) as a defensive measure
against a small number of known upstream duplicate (repair_event_pk,
claim_pk) rows in Claim Validation Summary, caused by validation rules that
flag claims belonging to a different repair event than the one recorded on
the rule's own CVR row (tracked separately for a fix in the Claim Validation
pipeline). Summing is a no-op for the normal case (single row per claim_pk).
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
)
def compute(output: LightweightOutput, claim_summary: LightweightInput) -> None:
    summary_df = claim_summary.polars()

    result = (
        summary_df
        .group_by("claim_pk")
        .agg(
            pl.col("claim_contestable_cost").sum().alias("claim_contestable_cost"),
        )
    )

    output.write_table(sanitize_nan(result))
