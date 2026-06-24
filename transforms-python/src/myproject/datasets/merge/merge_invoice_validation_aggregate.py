import json

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.invoice import InvoiceValidationAggregate


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.33cd6b0e-e358-4926-bfe2-3b287a2131e9", checks=InvoiceValidationAggregate.checks(),
    ),
    link=Input("ri.foundry.main.dataset.fd4a5bc2-1c77-4c82-8aa1-fe308500612b"),
    revs=Input("ri.foundry.main.dataset.42a5c307-45d8-40c3-8c1a-820ea97c39ea"),
    invoice=Input("ri.foundry.main.dataset.6da62128-0253-4c98-908b-64df7014d9e9"),
    cvr=Input("ri.foundry.main.dataset.f6343fe3-21bd-4cd6-adc2-5542fbd40176"),
)
def compute(
    output_dataset: LightweightOutput,
    link: LightweightInput,
    revs: LightweightInput,
    invoice: LightweightInput,
    cvr: LightweightInput,
) -> None:
    link_df = link.polars()
    revs_df = revs.polars()
    invoice_df = invoice.polars().select("invoice_pk", "total_cost_usd")
    cvr_df = cvr.polars()

    # ── Join REVS onto the invoice→repair_event bridge ────────────────────────
    joined = revs_df.join(link_df, on="repair_event_pk", how="inner")

    # ── Main aggregation (Groups 1–4) ─────────────────────────────────────────
    agg = joined.group_by("invoice_pk").agg(
        [
            # Group 1: repair event counts by flag level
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
            # Group 2: critical aggregates
            pl.col("contestable_under_critical")
            .sum()
            .alias("contestable_cost_critical"),
            (pl.col("critical_validation_count") > 0)
            .sum()
            .cast(pl.Int32)
            .alias("repair_events_critical_count"),
            pl.col("critical_validation_count")
            .sum()
            .cast(pl.Int32)
            .alias("total_critical_flag_count"),
            # Group 3: warning aggregates
            pl.col("contestable_under_warning")
            .sum()
            .alias("contestable_cost_warning"),
            (pl.col("warning_validation_count") > 0)
            .sum()
            .cast(pl.Int32)
            .alias("repair_events_warning_count"),
            pl.col("warning_validation_count")
            .sum()
            .cast(pl.Int32)
            .alias("total_warning_flag_count"),
            # Group 4: combined contestable cost
            pl.col("total_contestable_cost").sum().alias("total_contestable_cost"),
        ]
    )

    # ── Triggered critical rules ───────────────────────────────────────────────
    critical_rules = (
        joined.filter(pl.col("critical_validation_count") > 0)
        .select("invoice_pk", "triggered_rules")
        .explode("triggered_rules")
        .filter(pl.col("triggered_rules").is_not_null())
        .group_by("invoice_pk")
        .agg(pl.col("triggered_rules").unique().sort().alias("triggered_critical_rules"))
    )

    # ── Triggered warning rules ────────────────────────────────────────────────
    warning_rules = (
        joined.filter(pl.col("warning_validation_count") > 0)
        .select("invoice_pk", "triggered_rules")
        .explode("triggered_rules")
        .filter(pl.col("triggered_rules").is_not_null())
        .group_by("invoice_pk")
        .agg(pl.col("triggered_rules").unique().sort().alias("triggered_warning_rules"))
    )

    # ── Rule distribution helper ───────────────────────────────────────────────
    def _serialize_rule_dist(rules: list) -> str:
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

    def _build_rule_dist(severity: str) -> pl.DataFrame:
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
                .map_elements(_serialize_rule_dist, return_dtype=pl.Utf8)
                .alias("rule_distribution")
            )
            .select("invoice_pk", "rule_distribution")
        )

    # ── Warning rule distribution ──────────────────────────────────────────────
    warning_dist = _build_rule_dist("warning").rename(
        {"rule_distribution": "warning_rule_distribution"}
    )

    # ── Critical rule distribution ─────────────────────────────────────────────
    critical_dist = _build_rule_dist("critical").rename(
        {"rule_distribution": "critical_rule_distribution"}
    )

    # ── Assemble final result ──────────────────────────────────────────────────
    result = (
        agg.join(critical_rules, on="invoice_pk", how="left")
        .join(warning_rules, on="invoice_pk", how="left")
        .join(warning_dist, on="invoice_pk", how="left")
        .join(critical_dist, on="invoice_pk", how="left")
        .join(invoice_df, on="invoice_pk", how="left")
        .with_columns(
            [
                # contestable_cost_ratio: total contestable / total invoice cost (USD)
                pl.when(pl.col("total_cost_usd") > 0)
                .then(pl.col("total_contestable_cost") / pl.col("total_cost_usd"))
                .otherwise(None)
                .alias("contestable_cost_ratio"),
                # contestable_cost_ratio_critical: critical contestable / total invoice cost (USD)
                pl.when(pl.col("total_cost_usd") > 0)
                .then(pl.col("contestable_cost_critical") / pl.col("total_cost_usd"))
                .otherwise(None)
                .alias("contestable_cost_ratio_critical"),
            ]
        )
        .drop("total_cost_usd")
        .select(InvoiceValidationAggregate.COLUMNS)
    )

    output_dataset.write_table(result)
