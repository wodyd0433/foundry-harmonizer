"""HKMC Invoice — Groups warranty claims by invoice_id + project to produce Invoice objects.

HKMC structure:
  - 2 sites (HQ / WA), monthly invoicing
  - Multiple projects in 1 month/site → one Invoice per project per month per site
  - invoice_pk = HKMC-{invoice_id}-{project}  (e.g., HKMC-HQ_202604-HQ_2604_001)

Also produces:
  - Invoice-Claim link table (one row per claim)
  - Invoice-Project link table (1:1, one invoice → one project)
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.invoice import Invoice, InvoiceClaimLink, InvoiceProjectLink
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.608e0a92-0eb3-47f3-9807-ca6b06340d02",
        checks=Invoice.checks(),
    ),
    output_link=Output(
        "ri.foundry.main.dataset.8a96e4c8-d691-472b-b201-86f7ebe53734",
        checks=InvoiceClaimLink.checks(),
    ),
    output_invoice_project_link=Output(
        "ri.foundry.main.dataset.ccd03b34-a0ed-4a48-a309-28ea51ede1d8",
        checks=InvoiceProjectLink.checks(),
    ),
    hkmc_warranty_claim=Input("ri.foundry.main.dataset.99a4936b-9c88-4a72-9b95-9b55a36303b9"),
)
def compute(
    output_dataset: LightweightOutput,
    output_link: LightweightOutput,
    output_invoice_project_link: LightweightOutput,
    hkmc_warranty_claim: LightweightInput,
):
    claims_df = hkmc_warranty_claim.polars()
    claims_df = claims_df.filter(pl.col("invoice_date").is_not_null() & pl.col("invoice_id").is_not_null())

    # invoice_pk: one per project per site per month (e.g., HKMC-HQ_202604-HQ_2604_001)
    claims_with_pk = claims_df.with_columns(
        (
            pl.lit(Customer.HKMC) + pl.lit("-")
            + pl.col("invoice_id").cast(pl.Utf8) + pl.lit("-")
            + pl.col("project").fill_null("").cast(pl.Utf8)
        ).alias("invoice_pk"),
    )

    # Invoice-Claim Link (one row per claim)
    link_df = claims_with_pk.select(
        pl.col("invoice_pk").alias(InvoiceClaimLink.invoice_pk),
        pl.col("claim_pk").alias(InvoiceClaimLink.claim_pk),
        pl.col("repair_event_pk").alias(InvoiceClaimLink.repair_event_pk),
    )
    output_link.write_table(link_df)

    # Invoice-Project Link (1:1 — each invoice maps to exactly one project)
    inv_proj_link = (
        claims_with_pk
        .select(
            pl.col("invoice_pk"),
            (pl.lit(Customer.HKMC) + pl.lit("-") + pl.col("project").fill_null("")).alias("project_pk"),
        )
        .filter(pl.col("invoice_pk").is_not_null() & pl.col("project_pk").is_not_null())
        .unique()
    )
    output_invoice_project_link.write_table(inv_proj_link)

    # ---------- Exclude refund / rebill claims from cost aggregation ----------
    # For "not_lges_product" projects: exclude only negative (refund) claims,
    #   keeping WA rebill claims in cost sums (재청구 금액은 유지).
    # For all other projects: if ANY claim in the (invoice_id, project,
    #   repair_event_pk) group has negative total_cost_tf, exclude the entire
    #   group (both refund and rebill) → "original first-charge only" totals.
    _is_not_lges = pl.col("project").str.contains("not_lges_product")
    _is_refund = pl.col("total_cost_tf") < 0
    _has_refund_in_group = (
        _is_refund
        .any()
        .over(["invoice_id", "project", "repair_event_pk"])
    )

    claims_with_pk = claims_with_pk.with_columns(
        pl.when(_is_not_lges)
        .then(_is_refund)                # not_lges_product: 음수(환불)만 제외
        .otherwise(_has_refund_in_group)  # 그 외: 그룹 전체 제외
        .alias("_exclude_from_cost"),
    )

    _no_refund = ~pl.col("_exclude_from_cost")

    # Invoice aggregation — group by invoice_id + project
    invoices = claims_with_pk.group_by("invoice_id", "invoice_pk", "project").agg(
        pl.col("invoice_date").first().alias("invoice_date"),
        pl.len().cast(pl.Int64).alias("claim_count"),
        pl.col("labor_cost_tf").filter(_no_refund).sum().alias("labor_cost"),
        pl.col("part_cost_tf").filter(_no_refund).sum().alias("part_cost"),
        pl.col("extra_cost_tf").filter(_no_refund).sum().alias("extra_cost"),
        pl.col("total_cost_tf").filter(_no_refund).sum().alias("total_cost"),
        pl.col("currency_code").drop_nulls().mode().first().alias("currency_code"),
        pl.col("exchange_rate_to_usd").mean().alias("exchange_rate_to_usd"),
        pl.col("labor_cost_usd_tf").filter(_no_refund).sum().alias("labor_cost_usd"),
        pl.col("part_cost_usd_tf").filter(_no_refund).sum().alias("part_cost_usd"),
        pl.col("extra_cost_usd_tf").filter(_no_refund).sum().alias("extra_cost_usd"),
        pl.col("total_cost_usd_tf").filter(_no_refund).sum().alias("total_cost_usd"),
        pl.col("claim_category").drop_nulls().unique().sort().alias("claim_categories"),
    )

    result = invoices.select(
        pl.col("invoice_pk").alias(Invoice.invoice_pk),
        pl.col("invoice_id").alias(Invoice.invoice_id),
        pl.lit(Customer.HKMC).alias(Invoice.customer_id),
        pl.when(pl.col("project").is_not_null())
        .then(pl.concat_list(pl.col("project")))
        .otherwise(pl.lit([], dtype=pl.List(pl.Utf8)))
        .alias(Invoice.project),
        pl.when(pl.col("project").is_not_null())
        .then(pl.concat_list(pl.lit(Customer.HKMC) + pl.lit("-") + pl.col("project")))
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
        (pl.lit(Customer.HKMC) + pl.lit(" Invoice ") + pl.col("invoice_id").cast(pl.Utf8) + pl.lit(" ") + pl.col("project").fill_null("").cast(pl.Utf8)).alias(Invoice.title),
    )

    output_dataset.write_table(
        result.select(Invoice.SCHEMA.names()).cast(Invoice.SCHEMA)
    )
