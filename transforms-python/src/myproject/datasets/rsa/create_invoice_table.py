"""RSA Invoice — Groups warranty claims by invoice_id + invoice_date to produce Invoice objects.

세션22: invoice_pk에서 project를 제거하고 invoice_id + invoice_date 단위로 통합했다.
그 전에는 invoice_pk가 `RSA-{project}-{invoice_date}-{invoice_id}` 형식이라 project가
키에 포함되어 있었는데, 실측 결과 RSA 실제 인보이스 135건 중 112건(83%, 최대 9개
project)이 여러 project의 claim을 함께 담고 있어서 실제로는 한 장인 인보이스가
Invoice/Billing Entry/Settlement에서 최대 9개로 쪼개지는 문제가 있었다(CS가 실제로
협상하는 단위는 인보이스 문서 1장이지, project별 조각이 아니다).

공통 Invoice 스키마는 애초에 이 케이스(인보이스 1개 : project 여러 개)를 지원하도록
설계되어 있다 — `Invoice.project`/`Invoice.project_pk`가 List 타입이고
`InvoiceProjectLink`가 N:M 브릿지 테이블이다. VW(`vw/create_invoice_table.py`)가
이미 동일 패턴(invoice_pk에는 project 미포함, project는 유니크 정렬 배열로 집계)을
쓰고 있어 그 방식을 그대로 따른다. RSA는 전 project가 EUR 단일 통화라 통화 충돌
없음을 사전에 확인했다.

invoice_id가 없는 claim(현재 0건)은 이전과 동일하게 `RSA-{invoice_date}-1`로
폴백한다.
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform
from ...schemas.invoice import Invoice, InvoiceClaimLink, InvoiceProjectLink
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.f8f7ddab-6bb8-4d96-9e35-7be5091e614f",
        checks=Invoice.checks(),
    ),
    output_link=Output("ri.foundry.main.dataset.2ae5e93d-7411-4798-ad56-6495b09912e7",
        checks=InvoiceClaimLink.checks(),
    ),
    output_invoice_project_link=Output(
        "ri.foundry.main.dataset.51cf875a-0494-4350-81af-972a6648e824",
        checks=InvoiceProjectLink.checks(),
    ),
    rsa_warranty_claim=Input("ri.foundry.main.dataset.98f41c8e-ae6c-4eb9-a666-141990f13501"),
)
def compute(
    output_dataset: LightweightOutput,
    output_link: LightweightOutput,
    output_invoice_project_link: LightweightOutput,
    rsa_warranty_claim: LightweightInput,
):
    claims_df = rsa_warranty_claim.polars()
    claims_df = claims_df.filter(pl.col("invoice_date").is_not_null())

    claims_with_pk = claims_df.with_columns(
        pl.when(pl.col("invoice_id").is_not_null())
        .then(
            pl.lit(Customer.RSA)
            + pl.lit("-")
            + pl.col("invoice_date").cast(pl.Utf8)
            + pl.lit("-")
            + pl.col("invoice_id").cast(pl.Utf8)
        )
        .otherwise(
            pl.lit(Customer.RSA)
            + pl.lit("-")
            + pl.col("invoice_date").cast(pl.Utf8)
            + pl.lit("-1")
        )
        .alias("invoice_pk"),
    )

    # -----------------------------------------------------------
    # 1. Invoice ↔ Claim link table
    # -----------------------------------------------------------
    link_df = claims_with_pk.select(
        pl.col("invoice_pk").alias(InvoiceClaimLink.invoice_pk),
        pl.col("claim_pk").alias(InvoiceClaimLink.claim_pk),
        pl.col("repair_event_pk").alias(InvoiceClaimLink.repair_event_pk),
    )
    output_link.write_table(link_df)

    # Invoice-Project Link (N:M, unique invoice_pk <-> project_pk pairs).
    # invoice_pk가 더 이상 project를 포함하지 않으므로 이제 실제로 N:M 관계가 된다
    # (인보이스 하나가 여러 project_pk와 연결될 수 있음).
    inv_proj_link = (
        claims_with_pk
        .select(
            pl.col("invoice_pk"),
            (Customer.RSA + pl.lit("-") + pl.col("project").fill_null("")).alias("project_pk"),
        )
        .filter(pl.col("invoice_pk").is_not_null() & pl.col("project_pk").is_not_null())
        .unique()
    )
    output_invoice_project_link.write_table(inv_proj_link)

    # -----------------------------------------------------------
    # 2. Invoice aggregation (invoice_pk = invoice_id + invoice_date 단위,
    #    project는 유니크 정렬 배열로 집계 — VW와 동일 패턴)
    # -----------------------------------------------------------
    invoices = claims_with_pk.group_by("invoice_pk").agg(
        pl.col("invoice_date").first().alias("invoice_date"),
        pl.col("invoice_id").first().alias("invoice_id"),
        pl.col("project").drop_nulls().unique().sort().alias("project"),
        (Customer.RSA + pl.lit("-") + pl.col("project"))
        .drop_nulls()
        .unique()
        .sort()
        .alias("project_pk"),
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
        pl.lit(Customer.RSA).alias(Invoice.customer_id),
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
        (
            pl.lit(Customer.RSA)
            + pl.lit(" Invoice ")
            + pl.col("invoice_id").fill_null("")
            + pl.lit(" ")
            + pl.col("invoice_date").cast(pl.Utf8)
        ).alias(Invoice.title),
    )

    output_dataset.write_table(
        result.select(Invoice.SCHEMA.names()).cast(Invoice.SCHEMA)
    )
