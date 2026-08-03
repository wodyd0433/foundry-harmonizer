"""BMW Invoice — Groups warranty claims by invoice_date + project to produce Invoice objects."""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.invoice import Invoice, InvoiceClaimLink, InvoiceProjectLink
from ...schemas.customer import Customer


def _build_invoice(claims_df: pl.DataFrame):
    """Shared transformation logic for BMW invoice. Returns (invoice_df, link_df, inv_proj_link)."""
    claims_df = claims_df.filter(pl.col("invoice_date").is_not_null())

    claims_with_pk = claims_df.with_columns(
        pl.when(pl.col("invoice_id").is_not_null())
        .then(
            pl.lit(Customer.BMW)
            + pl.lit("-")
            + pl.col("project").fill_null("")
            + pl.lit("-")
            + pl.col("invoice_date").cast(pl.Utf8)
            + pl.lit("-")
            + pl.col("invoice_id").cast(pl.Utf8)
        )
        .otherwise(
            pl.lit(Customer.BMW)
            + pl.lit("-")
            + pl.col("project").fill_null("")
            + pl.lit("-")
            + pl.col("invoice_date").cast(pl.Utf8)
            + pl.lit("-1")
        )
        .alias("invoice_pk"),
    )

    link_df = claims_with_pk.select(
        pl.col("invoice_pk").alias(InvoiceClaimLink.invoice_pk),
        pl.col("claim_pk").alias(InvoiceClaimLink.claim_pk),
        pl.col("repair_event_pk").alias(InvoiceClaimLink.repair_event_pk),
    )

    # Invoice-Project Link (N:M, unique invoice_pk <-> project_pk pairs)
    inv_proj_link = (
        claims_with_pk
        .select(
            pl.col("invoice_pk"),
            (pl.lit(Customer.BMW) + pl.lit("-") + pl.col("project").fill_null("")).alias("project_pk"),
        )
        .filter(pl.col("invoice_pk").is_not_null() & pl.col("project_pk").is_not_null())
        .unique()
    )

    invoices = claims_with_pk.group_by("invoice_date", "project", "invoice_pk").agg(
        pl.col("invoice_id").first().alias("invoice_id"),
        pl.len().cast(pl.Int64).alias("claim_count"),
        pl.col("labor_cost_tf").sum().alias("labor_cost"),
        pl.col("part_cost_tf").sum().alias("part_cost"),
        pl.col("extra_cost_tf").sum().alias("extra_cost"),
        pl.col("total_cost_tf").sum().alias("total_cost"),
        pl.col("currency_code").drop_nulls().mode().first().alias("currency_code"),
        pl.col("exchange_rate_to_usd").mean().alias("exchange_rate_to_usd"),
        pl.col("labor_cost_usd_tf").sum().alias("labor_cost_usd"),
        pl.col("part_cost_usd_tf").sum().alias("part_cost_usd"),
        pl.col("extra_cost_usd_tf").sum().alias("extra_cost_usd"),
        pl.col("total_cost_usd_tf").sum().alias("total_cost_usd"),
        pl.col("claim_category").drop_nulls().unique().sort().alias("claim_categories"),
    )

    invoice_df = invoices.select(
        pl.col("invoice_pk").alias(Invoice.invoice_pk),
        pl.col("invoice_id").alias(Invoice.invoice_id),
        pl.lit(Customer.BMW).alias(Invoice.customer_id),
        pl.when(pl.col("project").is_not_null())
        .then(pl.concat_list(pl.col("project")))
        .otherwise(pl.lit([], dtype=pl.List(pl.Utf8)))
        .alias(Invoice.project),
        pl.when(pl.col("project").is_not_null())
        .then(pl.concat_list(pl.lit(Customer.BMW) + pl.lit("-") + pl.col("project")))
        .otherwise(pl.lit([], dtype=pl.List(pl.Utf8)))
        .alias(Invoice.project_pk),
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
        (
            pl.lit(Customer.BMW)
            + pl.lit(" Invoice ")
            + pl.col("project").fill_null("")
            + pl.lit(" ")
            + pl.col("invoice_date").cast(pl.Utf8)
        ).alias(Invoice.title),
    )

    invoice_df = invoice_df.select(Invoice.SCHEMA.names()).cast(Invoice.SCHEMA)
    return invoice_df, link_df, inv_proj_link


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.3df68414-b9f3-43d3-bbbf-144613467336",
        checks=Invoice.checks(),
    ),
    output_link=Output(
        "ri.foundry.main.dataset.4a25feb7-8939-4736-93a8-5721fe6599fb",
        checks=InvoiceClaimLink.checks(),
    ),
    output_invoice_project_link=Output(
        "ri.foundry.main.dataset.1d75e526-ab62-4c3e-937f-ae2a2f8a20dc",
        checks=InvoiceProjectLink.checks(),
    ),
    bmw_warranty_claim=Input("ri.foundry.main.dataset.4e06b41b-3688-4430-b6e3-8757cb3b473c"),
)
def compute_1(
    output_dataset: LightweightOutput,
    output_link: LightweightOutput,
    output_invoice_project_link: LightweightOutput,
    bmw_warranty_claim: LightweightInput,
):
    invoice_df, link_df, inv_proj_link = _build_invoice(bmw_warranty_claim.polars())
    output_link.write_table(link_df)
    output_invoice_project_link.write_table(inv_proj_link)
    output_dataset.write_table(invoice_df)


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.73a120d9-b0d6-428f-8729-4e3f4055ded8",
        checks=Invoice.checks(),
    ),
    output_link=Output(
        "ri.foundry.main.dataset.6be6b39d-5d5b-4b87-9d41-793e01ad0938",
        checks=InvoiceClaimLink.checks(),
    ),
    output_invoice_project_link=Output(
        "ri.foundry.main.dataset.03b99434-0ab9-43e1-8401-45f151cb8146",
        checks=InvoiceProjectLink.checks(),
    ),
    bmw_warranty_claim=Input("ri.foundry.main.dataset.eb3e81c7-1606-44b0-bff4-bd2a848e9032"),
)
def compute_2(
    output_dataset: LightweightOutput,
    output_link: LightweightOutput,
    output_invoice_project_link: LightweightOutput,
    bmw_warranty_claim: LightweightInput,
):
    invoice_df, link_df, inv_proj_link = _build_invoice(bmw_warranty_claim.polars())
    output_link.write_table(link_df)
    output_invoice_project_link.write_table(inv_proj_link)
    output_dataset.write_table(invoice_df)
