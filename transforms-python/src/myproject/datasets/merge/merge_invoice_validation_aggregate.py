import json

import polars as pl
from ..shared import sanitize_nan
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.invoice import InvoiceValidationAggregate

_SEVERITIES = ["critical", "warning", "info", "pass"]


def _rule_dist_serialize(rules: list) -> str:
    return json.dumps(
        {
            r["validation_type"]: {
                "event_count": int(r["event_count"]),
                "contestable_amount": round(float(r["contestable_amount"] or 0.0), 2),
            }
            for r in sorted(rules, key=lambda x: -x["event_count"])
        },
        ensure_ascii=False,
    )


def _build_rule_dist(cvr_df: pl.DataFrame, link_df: pl.DataFrame, severity: str) -> pl.DataFrame:
    return (
        cvr_df.filter((pl.col("severity") == severity) & pl.col("is_flagged"))
        .join(link_df, on="repair_event_pk", how="inner")
        .group_by(["invoice_pk", "validation_type"])
        .agg(
            [
                pl.col("repair_event_pk").n_unique().alias("event_count"),
                pl.col("contestable_amount").sum().alias("contestable_amount"),
            ]
        )
        .group_by("invoice_pk")
        .agg(
            pl.struct(["validation_type", "event_count", "contestable_amount"]).alias(
                "rules_data"
            )
        )
        .with_columns(
            pl.col("rules_data")
            .map_elements(_rule_dist_serialize, return_dtype=pl.Utf8)
            .alias("rule_distribution")
        )
        .select("invoice_pk", "rule_distribution")
    )


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.33cd6b0e-e358-4926-bfe2-3b287a2131e9",
        checks=InvoiceValidationAggregate.checks(),
    ),
    link=Input("ri.foundry.main.dataset.1c85ab39-8b01-43b5-9f29-6c52eb2e645e"),
    revs=Input("ri.foundry.main.dataset.42a5c307-45d8-40c3-8c1a-820ea97c39ea"),
    invoice=Input("ri.foundry.main.dataset.6da62128-0253-4c98-908b-64df7014d9e9"),
    cvr=Input("ri.foundry.main.dataset.f6343fe3-21bd-4cd6-adc2-5542fbd40176"),
    warranty_claim=Input("ri.foundry.main.dataset.2a81761b-38d7-4f71-9a7c-c2a778bc8d9d"),
    claim_summary=Input("ri.foundry.main.dataset.30be1b43-f2eb-4267-8c7c-b1f2acf22897"),
)
def compute(
    output_dataset: LightweightOutput,
    link: LightweightInput,
    revs: LightweightInput,
    invoice: LightweightInput,
    cvr: LightweightInput,
    warranty_claim: LightweightInput,
    claim_summary: LightweightInput,
) -> None:
    # Exclude claims without an invoice_pk (e.g. BMW, which doesn't yet produce
    # invoice_pk in its harmonised link table). Those claims will be included once
    # the BMW invoice-claim link is updated by the POC team.
    link_df = link.polars().filter(pl.col("invoice_pk").is_not_null())
    revs_df = revs.polars()
    invoice_df = invoice.polars().select("invoice_pk", "total_cost_usd", "total_cost")
    cvr_df = cvr.polars()
    wc_df = warranty_claim.polars().select("claim_pk", "total_cost_tf")
    claim_summary_df = claim_summary.polars().select(
        "claim_pk", "highest_severity", "claim_contestable_cost",
        "claim_contestable_cost_critical", "claim_contestable_cost_warning",
        "claim_contestable_cost_info",
    )

    # ── Repair-event link (invoice_pk ↔ repair_event_pk, deduplicated) ────────
    re_link_df = link_df.select("invoice_pk", "repair_event_pk").unique()

    # ── Group 1–4: existing RE-level aggregation ──────────────────────────────
    joined = revs_df.join(re_link_df, on="repair_event_pk", how="inner")

    agg = joined.group_by("invoice_pk").agg(
        [
            pl.len().cast(pl.Int32).alias("repair_event_count"),
            (
                (pl.col("critical_validation_count") > 0)
                | (pl.col("warning_validation_count") > 0)
            )
            .sum()
            .cast(pl.Int32)
            .alias("critical_warning_repair_event_count"),
            (
                (pl.col("critical_validation_count") == 0)
                & (pl.col("warning_validation_count") == 0)
            )
            .sum()
            .cast(pl.Int32)
            .alias("info_pass_repair_event_count"),
            pl.col("contestable_under_critical").sum().alias("contestable_cost_critical"),
            (pl.col("critical_validation_count") > 0)
            .sum()
            .cast(pl.Int32)
            .alias("repair_events_critical_count"),
            pl.col("critical_validation_count").sum().cast(pl.Int32).alias("total_critical_flag_count"),
            pl.col("contestable_under_warning").sum().alias("contestable_cost_warning"),
            (pl.col("warning_validation_count") > 0)
            .sum()
            .cast(pl.Int32)
            .alias("repair_events_warning_count"),
            pl.col("warning_validation_count").sum().cast(pl.Int32).alias("total_warning_flag_count"),
            # NOTE: total_contestable_cost is now derived from per-claim contestable
            # (in the claim_pivot join below) to avoid cross-invoice leakage.
            # RE-level MECE totals include contestable from ALL claims in the RE,
            # including claims on other invoices. Per-claim scoping is correct.
        ]
    )

    # ── Triggered rules ───────────────────────────────────────────────────────
    critical_rules = (
        joined.filter(pl.col("critical_validation_count") > 0)
        .select("invoice_pk", "triggered_rules")
        .explode("triggered_rules")
        .filter(pl.col("triggered_rules").is_not_null())
        .group_by("invoice_pk")
        .agg(pl.col("triggered_rules").unique().sort().alias("triggered_critical_rules"))
    )
    warning_rules = (
        joined.filter(pl.col("warning_validation_count") > 0)
        .select("invoice_pk", "triggered_rules")
        .explode("triggered_rules")
        .filter(pl.col("triggered_rules").is_not_null())
        .group_by("invoice_pk")
        .agg(pl.col("triggered_rules").unique().sort().alias("triggered_warning_rules"))
    )

    warning_dist = _build_rule_dist(cvr_df, re_link_df, "warning").rename(
        {"rule_distribution": "warning_rule_distribution"}
    )
    critical_dist = _build_rule_dist(cvr_df, re_link_df, "critical").rename(
        {"rule_distribution": "critical_rule_distribution"}
    )

    # ── Group 5: claim-centric cost breakdown by highest_severity ─────────────
    #
    # Exact computation from Claim Validation Summary — no apportionment.
    # claim_contestable_cost is computed directly from the MECE per-claim
    # bucket/terminal/additive breakdown in compute_contestable_cost.py,
    # which has access to the full entity hierarchy.
    #
    # Negative values are included — they represent amounts POC owes back.
    #
    claims_enriched = (
        link_df.select("invoice_pk", "claim_pk")
        .join(claim_summary_df, on="claim_pk", how="left")   # + highest_severity, claim_contestable_cost
        .join(wc_df,            on="claim_pk", how="left")   # + total_cost_tf
        .with_columns(pl.col("highest_severity").fill_null("pass"))
    )

    # Step C — aggregate all severity columns in a single group_by on invoice_pk.
    # Using conditional aggregation avoids pivot() which can produce duplicate
    # index rows when invoice_pk appears with multiple highest_severity values.
    sev = pl.col("highest_severity")
    claim_pivot = claims_enriched.group_by("invoice_pk").agg(
        [
            # counts
            (sev == "critical").sum().cast(pl.Int32).alias("claim_count_critical"),
            (sev == "warning").sum().cast(pl.Int32).alias("claim_count_warning"),
            (sev == "info").sum().cast(pl.Int32).alias("claim_count_info"),
            (sev == "pass").sum().cast(pl.Int32).alias("claim_count_pass"),
            # total_cost_tf (after TF)
            pl.col("total_cost_tf").filter(sev == "critical").sum().alias("claim_total_cost_tf_critical"),
            pl.col("total_cost_tf").filter(sev == "warning").sum().alias("claim_total_cost_tf_warning"),
            pl.col("total_cost_tf").filter(sev == "info").sum().alias("claim_total_cost_tf_info"),
            pl.col("total_cost_tf").filter(sev == "pass").sum().alias("claim_total_cost_tf_pass"),
            # Contestable cost — FIXED: use the accurate per-entity severity split
            # from Claim Validation Summary (claim_contestable_cost_critical/
            # _warning/_info) instead of bucketing a claim's ENTIRE contestable
            # cost by its overall highest_severity. A claim can have both a
            # critical-severity item win and a warning-severity item win at the
            # same time (common under rank-walk once winning entities target
            # different parts/items); the old `.filter(sev == X).sum()` approach
            # incorrectly counted the warning item's dollars as critical money
            # whenever the claim also carried any critical flag, inflating
            # contestable_cost_critical. 'pass' claims have no winning entities
            # by definition, so that bucket is left on the previous computation
            # (always ~0, unaffected by this fix).
            pl.col("claim_contestable_cost_critical").fill_null(0.0).sum().alias("claim_contestable_cost_critical"),
            pl.col("claim_contestable_cost_warning").fill_null(0.0).sum().alias("claim_contestable_cost_warning"),
            pl.col("claim_contestable_cost_info").fill_null(0.0).sum().alias("claim_contestable_cost_info"),
            pl.col("claim_contestable_cost").filter(sev == "pass").sum().alias("claim_contestable_cost_pass"),
        ]
    )

    # ── Assemble final result ──────────────────────────────────────────────────
    result = (
        agg
        .join(critical_rules, on="invoice_pk", how="left")
        .join(warning_rules, on="invoice_pk", how="left")
        .join(warning_dist, on="invoice_pk", how="left")
        .join(critical_dist, on="invoice_pk", how="left")
        .join(invoice_df, on="invoice_pk", how="left")
        .drop("total_cost_usd")
        .join(claim_pivot, on="invoice_pk", how="left")
        .with_columns(
            [
                # Derive contestable costs from per-claim amounts (scoped to claims
                # on THIS invoice) instead of RE-level sums. RE-level sums include
                # contestable from ALL claims in the RE, including claims on other
                # invoices, and aren't capped at per-claim TF costs.
                (
                    pl.col("claim_contestable_cost_critical").fill_null(0.0)
                    + pl.col("claim_contestable_cost_warning").fill_null(0.0)
                    + pl.col("claim_contestable_cost_info").fill_null(0.0)
                    + pl.col("claim_contestable_cost_pass").fill_null(0.0)
                ).alias("total_contestable_cost"),
                pl.col("claim_contestable_cost_critical").fill_null(0.0)
                .alias("contestable_cost_critical"),
                pl.col("claim_contestable_cost_warning").fill_null(0.0)
                .alias("contestable_cost_warning"),
            ]
        )
        .with_columns(
            [
                # Use the invoice's local-currency total_cost as the denominator
                # because the contestable amounts are also in local currency.
                # Cap at 1.0: LGES can never recover more than they actually pay.
                pl.when(pl.col("total_cost") > 0)
                .then(
                    pl.min_horizontal(
                        pl.col("total_contestable_cost") / pl.col("total_cost"),
                        pl.lit(1.0),
                    )
                )
                .otherwise(None)
                .alias("contestable_cost_ratio"),
                pl.when(pl.col("total_cost") > 0)
                .then(
                    pl.min_horizontal(
                        pl.col("contestable_cost_critical") / pl.col("total_cost"),
                        pl.lit(1.0),
                    )
                )
                .otherwise(None)
                .alias("contestable_cost_ratio_critical"),
            ]
        )
        .drop("total_cost")
    )

    # ── Contestable ratio columns (for Data Health tracking) ─────────────────
    # These allow the Check framework to track which rows violate the invariant
    # (contestable should not exceed total TF cost per severity bucket).
    # Null when claim_total_cost_tf <= 0 (credit/reversal invoices).
    total_claim_cost_tf = (
        pl.col("claim_total_cost_tf_critical").fill_null(0.0)
        + pl.col("claim_total_cost_tf_warning").fill_null(0.0)
        + pl.col("claim_total_cost_tf_info").fill_null(0.0)
        + pl.col("claim_total_cost_tf_pass").fill_null(0.0)
    )
    result = result.with_columns(
        [
            pl.when(pl.col("claim_total_cost_tf_critical") > 0)
            .then(pl.col("claim_contestable_cost_critical") / pl.col("claim_total_cost_tf_critical"))
            .otherwise(None)
            .alias("claim_contestable_ratio_critical"),
            pl.when(pl.col("claim_total_cost_tf_warning") > 0)
            .then(pl.col("claim_contestable_cost_warning") / pl.col("claim_total_cost_tf_warning"))
            .otherwise(None)
            .alias("claim_contestable_ratio_warning"),
            # Overall: total contestable / sum of all claim TF costs
            pl.when(total_claim_cost_tf > 0)
            .then(pl.col("total_contestable_cost") / total_claim_cost_tf)
            .otherwise(None)
            .alias("claim_contestable_ratio_total"),
        ]
    )

    result = result.select(InvoiceValidationAggregate.COLUMNS)
    output_dataset.write_table(sanitize_nan(result))
