"""VW FA Invoice and schema-preserving invoice links.

Invoices are grouped by the full approved ``invoice_group_key`` from VW_FA_Harmonized.
Business ``invoice_id`` remains nullable. For compatibility, an ``ID-<normalized-id>``
group keeps the historical ``{customer_id}-<normalized-id>-Action`` PK; a missing-ID
group uses ``{customer_id}-FILE-<sha256>-Action``.

A later missing-ID → known-ID enrichment would therefore rekey the invoice. Supporting
that transition requires an explicit migration and old-to-new key mapping; this transform
deliberately does not create a stateful mapping.
"""
import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ....schemas.invoice import Invoice, InvoiceClaimLink, InvoiceProjectLink
from . import _constants as C
from .create_harmonized_table import require_invoice_technical_fields


def _clean_string_expr(column: str) -> pl.Expr:
    value = pl.col(column).cast(pl.Utf8, strict=False).str.strip_chars()
    return pl.when(value == "").then(pl.lit(None, dtype=pl.Utf8)).otherwise(value)


def _normalized_actual_id_expr(column: str = "_actual_invoice_id") -> pl.Expr:
    return _clean_string_expr(column).str.replace_all(r"\s+", "").str.to_uppercase()


def _raise_on_rows(frame: pl.DataFrame, message: str) -> None:
    if frame.height:
        raise ValueError(f"{message}; conflicting_rows={frame.height}")


def _claim_invoice_lookup(harmonized: pl.DataFrame) -> pl.DataFrame:
    """Build one validated invoice-group mapping per customer claim."""
    keyed = (
        C.add_pk_columns(require_invoice_technical_fields(harmonized.lazy()))
        .with_columns(C.claim_pk_expr().alias("claim_pk"))
        .collect()
    )

    missing_claim_keys = keyed.filter(
        pl.col("customer_id").is_null() | pl.col("claim_pk").is_null()
    )
    _raise_on_rows(missing_claim_keys, "VW FA harmonized rows have null claim identity")

    claim_groups = keyed.group_by(["customer_id", "claim_pk"]).agg(
        pl.col("invoice_group_key").n_unique().alias("_group_count")
    )
    _raise_on_rows(
        claim_groups.filter(pl.col("_group_count") != 1),
        "Each VW FA (customer_id, claim_pk) must map to exactly one invoice_group_key",
    )

    actual_ids = keyed.with_columns(
        _normalized_actual_id_expr("invoice_id").alias("_normalized_actual_invoice_id"),
        _clean_string_expr("invoice_id").alias("_display_invoice_id"),
    )
    group_actual_ids = actual_ids.group_by(["customer_id", "invoice_group_key"]).agg(
        pl.col("_normalized_actual_invoice_id")
        .drop_nulls()
        .n_unique()
        .alias("_normalized_actual_id_count"),
        pl.col("_display_invoice_id")
        .drop_nulls()
        .unique()
        .sort()
        .first()
        .alias("_actual_invoice_id"),
    )
    _raise_on_rows(
        group_actual_ids.filter(pl.col("_normalized_actual_id_count") > 1),
        "Each VW FA invoice_group_key may contain at most one normalized actual invoice ID",
    )

    claim_map = keyed.select(
        "customer_id", "claim_pk", "invoice_group_key"
    ).unique()
    return claim_map.join(
        group_actual_ids.select(
            "customer_id", "invoice_group_key", "_actual_invoice_id"
        ),
        on=["customer_id", "invoice_group_key"],
        how="left",
        validate="m:1",
    )


def _validated_claim_mapping(claim_invoice_lookup: pl.DataFrame) -> pl.DataFrame:
    required = {"claim_pk", "customer_id", "invoice_group_key", "_actual_invoice_id"}
    missing = sorted(required - set(claim_invoice_lookup.columns))
    if missing:
        raise ValueError("Claim invoice lookup is missing columns: " + ", ".join(missing))

    lookup = claim_invoice_lookup.with_columns(
        _clean_string_expr("invoice_group_key").alias("invoice_group_key"),
        _clean_string_expr("_actual_invoice_id").alias("_actual_invoice_id"),
        _normalized_actual_id_expr().alias("_normalized_actual_invoice_id"),
    )
    _raise_on_rows(
        lookup.filter(pl.col("invoice_group_key").is_null()),
        "All VW FA claims must have an invoice_group_key before joining",
    )
    actual_present = pl.col("_normalized_actual_invoice_id").is_not_null()
    valid_group = pl.when(actual_present).then(
        pl.col("invoice_group_key")
        == pl.concat_str([pl.lit("ID-"), pl.col("_normalized_actual_invoice_id")])
    ).otherwise(
        pl.col("invoice_group_key").str.contains(r"^FILE-[0-9a-f]{64}$")
    )
    _raise_on_rows(
        lookup.filter(~valid_group.fill_null(False)),
        "Claim invoice lookup contains an invalid invoice_group_key; raw/path-like source identities are forbidden",
    )

    claim_groups = lookup.group_by(["customer_id", "claim_pk"]).agg(
        pl.col("invoice_group_key").n_unique().alias("_group_count")
    )
    _raise_on_rows(
        claim_groups.filter(pl.col("_group_count") != 1),
        "Each VW FA (customer_id, claim_pk) must map to exactly one invoice_group_key",
    )

    group_actual = lookup.group_by(["customer_id", "invoice_group_key"]).agg(
        pl.col("_normalized_actual_invoice_id")
        .drop_nulls()
        .n_unique()
        .alias("_normalized_actual_id_count"),
        pl.col("_actual_invoice_id")
        .drop_nulls()
        .unique()
        .sort()
        .first()
        .alias("_deterministic_invoice_id"),
    )
    _raise_on_rows(
        group_actual.filter(pl.col("_normalized_actual_id_count") > 1),
        "Each VW FA invoice_group_key may contain at most one normalized actual invoice ID",
    )

    claim_map = lookup.select(
        "customer_id", "claim_pk", "invoice_group_key"
    ).unique()
    return claim_map.join(
        group_actual.select(
            "customer_id", "invoice_group_key", "_deterministic_invoice_id"
        ).rename({"_deterministic_invoice_id": "_actual_invoice_id"}),
        on=["customer_id", "invoice_group_key"],
        how="left",
        validate="m:1",
    )


def _build_invoice_outputs(
    claims: pl.DataFrame, claim_invoice_lookup: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Build Invoice, InvoiceClaimLink, and InvoiceProjectLink at group grain."""
    missing_claim_identity = claims.filter(
        pl.col("customer_id").is_null() | pl.col("claim_pk").is_null()
    )
    _raise_on_rows(missing_claim_identity, "VW FA Warranty Claim has null claim identity")

    duplicate_claims = (
        claims.group_by(["customer_id", "claim_pk"])
        .len()
        .filter(pl.col("len") != 1)
    )
    _raise_on_rows(
        duplicate_claims,
        "VW FA Warranty Claim must have one row per (customer_id, claim_pk)",
    )
    _raise_on_rows(
        claims.filter(pl.col("project").is_null()),
        "VW FA Warranty Claim has null project; invoice rows cannot be dropped silently",
    )

    mapping = _validated_claim_mapping(claim_invoice_lookup)
    claims_with_pk = claims.join(
        mapping,
        on=["claim_pk", "customer_id"],
        how="left",
        validate="1:1",
    )
    _raise_on_rows(
        claims_with_pk.filter(pl.col("invoice_group_key").is_null()),
        "All VW FA claims must have exactly one invoice_group_key before joining",
    )
    claims_with_pk = claims_with_pk.with_columns(
        pl.col("_actual_invoice_id").alias("invoice_id"),
        C.invoice_pk_expr().alias("invoice_pk"),
    )

    claim_link = (
        claims_with_pk.select(
            pl.col("invoice_pk").alias(InvoiceClaimLink.invoice_pk),
            pl.col("claim_pk").alias(InvoiceClaimLink.claim_pk),
            pl.col("repair_event_pk").alias(InvoiceClaimLink.repair_event_pk),
        )
        .unique()
        .select(InvoiceClaimLink.SCHEMA.names())
        .cast(InvoiceClaimLink.SCHEMA)
    )

    project_link = (
        claims_with_pk.select(
            pl.col("invoice_pk").alias(InvoiceProjectLink.invoice_pk),
            pl.concat_str([pl.col("customer_id"), pl.col("project")], separator="-")
            .alias(InvoiceProjectLink.project_pk),
        )
        .unique()
        .select(InvoiceProjectLink.SCHEMA.names())
        .cast(InvoiceProjectLink.SCHEMA)
    )

    invoices = claims_with_pk.group_by(
        ["customer_id", "invoice_group_key", "invoice_pk"]
    ).agg(
        pl.col("project").unique().sort().alias("project"),
        pl.concat_str([pl.col("customer_id"), pl.col("project")], separator="-")
        .unique().sort().alias("project_pk"),
        pl.col("invoice_date").drop_nulls().sort().first().alias("invoice_date"),
        pl.col("_actual_invoice_id").drop_nulls().unique().sort().first().alias("invoice_id"),
        pl.len().cast(pl.Int64).alias("claim_count"),
        pl.col("labor_cost_tf").sum().alias("labor_cost"),
        pl.col("part_cost_tf").sum().alias("part_cost"),
        pl.col("extra_cost_tf").sum().alias("extra_cost"),
        pl.col("total_cost_tf").sum().alias("total_cost"),
        pl.col("currency_code").drop_nulls().mode().sort().first().alias("currency_code"),
        pl.col("exchange_rate_to_usd").mean().alias("exchange_rate_to_usd"),
        pl.col("labor_cost_usd_tf").sum().alias("labor_cost_usd"),
        pl.col("part_cost_usd_tf").sum().alias("part_cost_usd"),
        pl.col("extra_cost_usd_tf").sum().alias("extra_cost_usd"),
        pl.col("total_cost_usd_tf").sum().alias("total_cost_usd"),
        pl.col("claim_category").drop_nulls().unique().sort().alias("claim_categories"),
    )

    invoice = invoices.select(
        pl.col("invoice_pk").alias(Invoice.invoice_pk),
        pl.col("invoice_id").alias(Invoice.invoice_id),
        pl.col("customer_id").alias(Invoice.customer_id),
        pl.col("project").alias(Invoice.project),
        pl.col("project_pk").alias(Invoice.project_pk),
        pl.col("invoice_date").alias(Invoice.invoice_date),
        pl.col("claim_count").alias(Invoice.claim_count),
        pl.col("labor_cost").alias(Invoice.labor_cost),
        pl.col("part_cost").alias(Invoice.part_cost),
        pl.col("extra_cost").alias(Invoice.extra_cost),
        pl.col("total_cost").alias(Invoice.total_cost),
        pl.col("currency_code").alias(Invoice.currency_code),
        pl.col("exchange_rate_to_usd").alias(Invoice.exchange_rate_to_usd),
        pl.col("labor_cost_usd").alias(Invoice.labor_cost_usd),
        pl.col("part_cost_usd").alias(Invoice.part_cost_usd),
        pl.col("extra_cost_usd").alias(Invoice.extra_cost_usd),
        pl.col("total_cost_usd").alias(Invoice.total_cost_usd),
        pl.col("claim_categories").alias(Invoice.claim_categories),
        pl.when(pl.col("invoice_id").is_not_null())
        .then(pl.lit("VW FA Invoice ") + pl.col("invoice_id"))
        .otherwise(pl.lit("VW FA Invoice"))
        .alias(Invoice.title),
    ).select(Invoice.SCHEMA.names()).cast(Invoice.SCHEMA)

    return invoice, claim_link, project_link


@transform.using(
    output_dataset=Output("ri.foundry.main.dataset.bf08e132-1a06-4b9d-9762-589bf70e1be6", checks=Invoice.checks()),
    output_link=Output("ri.foundry.main.dataset.8968d302-6a38-4770-bfce-c987c7371b88", checks=InvoiceClaimLink.checks()),
    output_invoice_project_link=Output(
        "ri.foundry.main.dataset.752147c9-b988-4569-8aab-03b0f9f37de4", checks=InvoiceProjectLink.checks()
    ),
    vw_warranty_claim=Input("ri.foundry.main.dataset.f5428f01-b19c-4b62-931a-453f75cb4658"),
    vw_harmonized=Input("ri.foundry.main.dataset.0f8ade2a-344f-4c7d-bea2-90146830148d"),
)
def compute(
    output_dataset: LightweightOutput,
    output_link: LightweightOutput,
    output_invoice_project_link: LightweightOutput,
    vw_warranty_claim: LightweightInput,
    vw_harmonized: LightweightInput,
) -> None:
    lookup = _claim_invoice_lookup(vw_harmonized.polars())
    invoice, claim_link, project_link = _build_invoice_outputs(
        vw_warranty_claim.polars(), lookup
    )
    output_dataset.write_table(invoice)
    output_link.write_table(claim_link)
    output_invoice_project_link.write_table(project_link)
