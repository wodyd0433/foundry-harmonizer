"""PAG Invoice — Groups warranty claims by invoice_date + project to produce Invoice objects."""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.invoice import Invoice, InvoiceClaimLink, InvoiceProjectLink
from ...schemas.customer import Customer
from ._pk import pag_invoice_pk_expr, pag_project_pk_expr


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.5eedaef2-3d25-4fbb-a45e-921237d7940f",
        checks=Invoice.checks(),
    ),
    output_link=Output(
        "ri.foundry.main.dataset.5cc0b370-e4c2-42c9-a8dd-9fcf5741e162",
        checks=InvoiceClaimLink.checks(),
    ),
    output_invoice_project_link=Output(
        "ri.foundry.main.dataset.286f3c7c-2373-4885-b38d-0b9745b0909e",
        checks=InvoiceProjectLink.checks(),
    ),
    pag_warranty_claim=Input("ri.foundry.main.dataset.7292073b-61db-47c8-bdac-41c2e9af1ece"),
)
def compute(
    output_dataset: LightweightOutput,
    output_link: LightweightOutput,
    output_invoice_project_link: LightweightOutput,
    pag_warranty_claim: LightweightInput,
):
    # invoice_id / invoice_date가 없는 claim도 Invoice로 올린다. PPN 청구서 PDF가
    # 아직 들어오지 않은 debit note는 invoice_date가 비어 있을 뿐 실재하는 청구건이라,
    # 걸러내면 Invoice 객체와 Claim 링크에서 통째로 사라진다.
    claims_df = pag_warranty_claim.polars()

    # PK 규칙은 _pk 모듈이 소유한다.
    claims_with_pk = claims_df.with_columns(
        pag_invoice_pk_expr().alias("invoice_pk"),
    )

    link_df = claims_with_pk.select(
        pl.col("invoice_pk").alias(InvoiceClaimLink.invoice_pk),
        pl.col("claim_pk").alias(InvoiceClaimLink.claim_pk),
        pl.col("repair_event_pk").alias(InvoiceClaimLink.repair_event_pk),
    )
    output_link.write_table(link_df)

    # Invoice-Project Link (N:M, unique invoice_pk <-> project_pk pairs)
    inv_proj_link = (
        claims_with_pk
        .select(
            pl.col("invoice_pk"),
            pag_project_pk_expr().alias("project_pk"),
        )
        .filter(pl.col("invoice_pk").is_not_null() & pl.col("project_pk").is_not_null())
        .unique()
    )
    output_invoice_project_link.write_table(inv_proj_link)

    # invoice_pk(=invoice_id + invoice_date) 단위로 묶는다. 한 인보이스에 J1/J1PA가
    # 섞여 있으면 project는 배열로 모으고 금액은 프로젝트 구분 없이 합산한다.
    invoices = claims_with_pk.group_by("invoice_pk").agg(
        pl.col("invoice_date").first().alias("invoice_date"),
        pl.col("project").drop_nulls().unique().sort().alias("projects"),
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

    result = invoices.select(
        pl.col("invoice_pk").alias(Invoice.invoice_pk),
        pl.col("invoice_id").alias(Invoice.invoice_id),
        pl.lit(Customer.PAG).alias(Invoice.customer_id),
        pl.col("projects").alias(Invoice.project),
        pl.col("projects")
        .list.eval(pl.lit(Customer.PAG) + pl.lit("-") + pl.element())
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
            pl.lit(Customer.PAG)
            + pl.lit(" Invoice ")
            + pl.col("invoice_id").fill_null("")
            + pl.when(pl.col("invoice_date").is_not_null())
            .then(pl.lit(" ") + pl.col("invoice_date").cast(pl.Utf8))
            .otherwise(pl.lit(""))
        ).alias(Invoice.title),
    )

    output_dataset.write_table(
        result.select(Invoice.SCHEMA.names()).cast(Invoice.SCHEMA)
    )
