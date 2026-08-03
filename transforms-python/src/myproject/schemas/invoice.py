"""Invoice 및 Invoice link 데이터셋의 스키마와 검증 계약."""

import polars as pl
from transforms import expectations as E
from transforms.api import Check

from myproject.schemas._checks import check_label


class Invoice:
    SCHEMA = pl.Schema(
        {
            "invoice_pk": pl.Utf8,
            "invoice_id": pl.Utf8,
            "customer_id": pl.Utf8,
            "project": pl.List(pl.Utf8),
            "project_pk": pl.List(pl.Utf8),
            "invoice_date": pl.Date,
            "claim_count": pl.Int64,
            "labor_cost": pl.Float64,
            "part_cost": pl.Float64,
            "extra_cost": pl.Float64,
            "total_cost": pl.Float64,
            "currency_code": pl.Utf8,
            "exchange_rate_to_usd": pl.Float64,
            "labor_cost_usd": pl.Float64,
            "part_cost_usd": pl.Float64,
            "extra_cost_usd": pl.Float64,
            "total_cost_usd": pl.Float64,
            "claim_categories": pl.List(pl.Utf8),
            "title": pl.Utf8,
        }
    )

    PRIMARY_KEY = "invoice_pk"

    (
        invoice_pk,
        invoice_id,
        customer_id,
        project,
        project_pk,
        invoice_date,
        claim_count,
        labor_cost,
        part_cost,
        extra_cost,
        total_cost,
        currency_code,
        exchange_rate_to_usd,
        labor_cost_usd,
        part_cost_usd,
        extra_cost_usd,
        total_cost_usd,
        claim_categories,
        title,
    ) = SCHEMA.names()

    @classmethod
    def checks(cls, prefix: str = "") -> list[Check]:
        label = check_label(prefix)
        return [
            Check(E.primary_key(cls.PRIMARY_KEY), f"{label}Primary key", on_error="FAIL"),
            Check(E.schema().equals(cls.SCHEMA), f"{label}Schema", on_error="FAIL"),
        ]


class InvoiceValidationAggregate:
    """Aggregated validation metrics per invoice, derived from linked Repair Event Validation Summaries
    and Claim Validation Results. Intended as a second backing datasource for the Invoice object type."""

    COLUMNS = [
        "invoice_pk",
        # Group 1: Repair event counts
        "repair_event_count",
        "critical_warning_repair_event_count",
        "info_pass_repair_event_count",
        # Group 2: Critical aggregates
        "contestable_cost_critical",
        "repair_events_critical_count",
        "total_critical_flag_count",
        "triggered_critical_rules",
        # Group 3: Warning aggregates
        "contestable_cost_warning",
        "repair_events_warning_count",
        "total_warning_flag_count",
        "triggered_warning_rules",
        "warning_rule_distribution",
        "critical_rule_distribution",
        # Group 4: Combined contestable summary
        "total_contestable_cost",
        "contestable_cost_ratio",
        "contestable_cost_ratio_critical",
        # Group 5: Claim-centric cost breakdown by highest_severity
        # Counts
        "claim_count_critical",
        "claim_count_warning",
        "claim_count_info",
        "claim_count_pass",
        # Total cost after TF (default customers: use this)
        "claim_total_cost_tf_critical",
        "claim_total_cost_tf_warning",
        "claim_total_cost_tf_info",
        "claim_total_cost_tf_pass",
        # Contestable cost apportioned to claims by their RE's highest_severity
        "claim_contestable_cost_critical",
        "claim_contestable_cost_warning",
        "claim_contestable_cost_info",
        "claim_contestable_cost_pass",
        # Ratios: contestable / total_cost_tf per severity (null when tf cost <= 0)
        "claim_contestable_ratio_critical",
        "claim_contestable_ratio_warning",
        "claim_contestable_ratio_total",
    ]

    PRIMARY_KEY = "invoice_pk"

    @classmethod
    def checks(cls, prefix: str = "") -> list[Check]:
        label = check_label(prefix)
        return [
            Check(
                E.primary_key(cls.PRIMARY_KEY),
                "Primary key on invoice_pk",
                on_error="FAIL",
            ),
            Check(
                E.col("repair_event_count").gte(0),
                "repair_event_count non-negative",
                on_error="WARN",
            ),
            Check(
                E.col("contestable_cost_ratio").lte(1.0),
                "contestable_cost_ratio <= 1",
                on_error="WARN",
            ),
            # Non-negative contestable amounts
            Check(
                E.col("total_contestable_cost").gte(0),
                "total_contestable_cost non-negative",
                on_error="WARN",
            ),
            Check(
                E.col("contestable_cost_critical").gte(0),
                "contestable_cost_critical non-negative",
                on_error="WARN",
            ),
            # Contestable must not exceed total TF cost per severity.
            # Ratio columns are null when claim_total_cost_tf <= 0.
            Check(
                E.col("claim_contestable_ratio_critical").lte(1.0),
                "claim contestable ratio critical <= 1.0",
                on_error="WARN",
            ),
            Check(
                E.col("claim_contestable_ratio_warning").lte(1.0),
                "claim contestable ratio warning <= 1.0",
                on_error="WARN",
            ),
            # Total contestable must not exceed sum of all claim TF costs
            Check(
                E.col("claim_contestable_ratio_total").lte(1.0),
                "total contestable <= total claim TF cost",
                on_error="WARN",
            ),
        ]


class InvoiceProjectLink:
    """Bridge dataset linking Invoice to Project (N:M)."""

    SCHEMA = pl.Schema(
        {
            "invoice_pk": pl.Utf8,
            "project_pk": pl.Utf8,
        }
    )

    (
        invoice_pk,
        project_pk,
    ) = SCHEMA.names()

    @classmethod
    def checks(cls, prefix: str = "") -> list[Check]:
        label = check_label(prefix)
        return [
            Check(
                E.schema().equals(cls.SCHEMA),
                f"{label}InvoiceProjectLink Schema",
                on_error="FAIL",
            ),
        ]


class InvoiceClaimLink:
    """Bridge dataset linking Invoice to Warranty Claim (and Repair Event)."""

    SCHEMA = pl.Schema(
        {
            "invoice_pk": pl.Utf8,
            "claim_pk": pl.Utf8,
            "repair_event_pk": pl.Utf8,
        }
    )

    PRIMARY_KEY = "claim_pk"

    (
        invoice_pk,
        claim_pk,
        repair_event_pk,
    ) = SCHEMA.names()

    @classmethod
    def checks(cls, prefix: str = "") -> list[Check]:
        label = check_label(prefix)
        return [
            Check(
                E.primary_key(cls.PRIMARY_KEY),
                f"{label}Primary key on claim_pk",
                on_error="FAIL",
            ),
        ]
