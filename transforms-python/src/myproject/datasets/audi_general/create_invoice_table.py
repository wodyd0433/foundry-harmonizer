"""
Audi Field General Invoice — Harmonizer
=========================================
Creates Invoice + InvoiceClaimLink + InvoiceProjectLink from AUDI FG Warranty Claim.

Input  : AUDI FG Warranty Claim (6,665 rows)
Outputs:
  1. Invoice            (18 cols, ~84 rows — grouped by invoice_id + invoice_date)
  2. InvoiceClaimLink   (3 cols, 6,665 rows — invoice_pk ↔ claim_pk ↔ repair_event_pk)
  3. InvoiceProjectLink (2 cols, unique invoice_pk ↔ project_pk pairs)

Logic:
  - invoice_pk: "AUDI-{invoice_id}-{invoice_date}"
  - Groups by (invoice_pk) → aggregate costs (SUM _tf), claim_count, currency, rate
  - Link tables: distinct pairs from claims
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.invoice import Invoice, InvoiceClaimLink, InvoiceProjectLink
from ...schemas.customer import Customer


@transform.using(
    output_invoice=Output(
        "ri.foundry.main.dataset.f7210aa8-fdb6-458f-aee4-2128329e08e2",
        checks=Invoice.checks("Audi FG"),
    ),
    output_claim_link=Output(
        "ri.foundry.main.dataset.b62b56e2-39fc-43dd-a548-7ce9341332ee",
        checks=InvoiceClaimLink.checks("Audi FG"),
    ),
    output_project_link=Output(
        "ri.foundry.main.dataset.d97eabc1-7636-4120-b949-c3c4aa202c53",
        checks=InvoiceProjectLink.checks("Audi FG"),
    ),
    warranty_claim=Input("ri.foundry.main.dataset.c84c6c14-a283-4d6d-84cf-c03610793018"),
)
def compute(
    output_invoice: LightweightOutput,
    output_claim_link: LightweightOutput,
    output_project_link: LightweightOutput,
    warranty_claim: LightweightInput,
):
    df = warranty_claim.polars()

    # Filter out claims without invoice_date
    df = df.filter(pl.col("invoice_date").is_not_null())

    # ──────────────────────────────────────────────────────────────
    # Step 1: Generate invoice_pk
    # ──────────────────────────────────────────────────────────────
    df = df.with_columns(
        (
            pl.lit(Customer.AUDI)
            + pl.lit("-")
            + pl.col("invoice_id").fill_null("").cast(pl.Utf8)
            + pl.lit("-")
            + pl.col("invoice_date").cast(pl.Utf8)
        ).alias("invoice_pk"),
    )

    # ──────────────────────────────────────────────────────────────
    # Step 2: Invoice-Claim Link (all claims with their invoice_pk)
    # ──────────────────────────────────────────────────────────────
    claim_link = df.select(
        pl.col("invoice_pk").alias(InvoiceClaimLink.invoice_pk),
        pl.col("claim_pk").alias(InvoiceClaimLink.claim_pk),
        pl.col("repair_event_pk").alias(InvoiceClaimLink.repair_event_pk),
    )
    output_claim_link.write_table(claim_link)

    # ──────────────────────────────────────────────────────────────
    # Step 3: Invoice-Project Link (unique invoice_pk ↔ project_pk)
    # ──────────────────────────────────────────────────────────────
    project_link = (
        df.select(
            pl.col("invoice_pk"),
            (pl.lit(Customer.AUDI) + pl.lit("-") + pl.col("project").fill_null("")).alias("project_pk"),
        )
        .filter(pl.col("invoice_pk").is_not_null() & pl.col("project_pk").is_not_null())
        .unique()
    )
    output_project_link.write_table(project_link)

    # ──────────────────────────────────────────────────────────────
    # Step 4: Invoice (grouped by invoice_pk)
    #   Costs use _tf (post-TF) — GSW convention
    # ──────────────────────────────────────────────────────────────
    invoices = df.group_by("invoice_pk").agg(
        pl.col("invoice_id").first().alias(Invoice.invoice_id),
        pl.col("invoice_date").first().alias(Invoice.invoice_date),
        pl.col("project").drop_nulls().unique().sort().alias(Invoice.project),
        pl.concat_str([pl.lit(Customer.AUDI), pl.col("project")], separator="-")
        .drop_nulls().unique().sort().alias(Invoice.project_pk),
        pl.len().cast(pl.Int64).alias(Invoice.claim_count),
        # Costs (post-TF)
        pl.col("labor_cost_tf").sum().alias(Invoice.labor_cost),
        pl.col("part_cost_tf").sum().alias(Invoice.part_cost),
        pl.col("extra_cost_tf").sum().alias(Invoice.extra_cost),
        pl.col("total_cost_tf").sum().alias(Invoice.total_cost),
        # Currency
        pl.col("currency_code").drop_nulls().mode().first().alias(Invoice.currency_code),
        pl.col("exchange_rate_to_usd").mean().alias(Invoice.exchange_rate_to_usd),
        # USD costs (post-TF)
        pl.col("labor_cost_usd_tf").sum().alias(Invoice.labor_cost_usd),
        pl.col("part_cost_usd_tf").sum().alias(Invoice.part_cost_usd),
        pl.col("extra_cost_usd_tf").sum().alias(Invoice.extra_cost_usd),
        pl.col("total_cost_usd_tf").sum().alias(Invoice.total_cost_usd),
        pl.col("claim_category").drop_nulls().unique().sort().alias(Invoice.claim_categories),
    )

    result = invoices.with_columns(
        pl.lit(Customer.AUDI).alias(Invoice.customer_id),
        (
            pl.lit("AUDI FG Invoice ")
            + pl.col(Invoice.invoice_id).fill_null("")
            + pl.lit(" ")
            + pl.col(Invoice.invoice_date).cast(pl.Utf8)
        ).alias(Invoice.title),
    )

    result = result.select(Invoice.SCHEMA.names()).cast(Invoice.SCHEMA)
    output_invoice.write_table(result)
