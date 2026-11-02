"""VW Invoice — VW 원천에는 인보이스 번호/일자가 없어, 다른 제조사와 **동일한 공식**
(``customer + project + invoice_date``)으로 합성 인보이스를 생성한다.

invoice_date 는 상위 ``VW Warranty Claim`` (``vw/create_warranty_table.py``) 에서
**2026-02-23 으로 하드코딩**되어 전파된 값을 그대로 사용한다. 따라서
invoice_pk = ``VW-{project}-2026-02-23`` 이며, VW invoice 는 project 당 1개
(MEB_VW, Invalid_VW)로 묶인다.

ClaimGuard 는 Invoice 객체를 최상위 진입 그레인으로 사용하므로, VW Invoice 가 없으면
VW 가 ClaimGuard 에서 0 건으로 표시된다.

[그레인 / 키]
  - invoice_pk   = ``{customer_id}-{invoice_date}-{invoice_id|1}-Specific``
                   (예: ``VW_VW-2026-02-23-1-Specific``). Field General 과 동일하게 project 를
                   키에서 제외 → 브랜드·청구 배치당 invoice 1개, project 는 리스트로 보존
                   (예: ``[MEB, non_lges, unmatched]``). Excel 다운로드도 invoice 단위로 합쳐진다.
  - invoice_id   = 원천 인보이스 번호 없음 → null (키에는 ``1`` 로 대체)
  - invoice_date = 상위 VW Warranty Claim 에서 전파된 브랜드별 배치 invoice_date

[Cost] 다른 제조사와 동일하게 Warranty Claim 의 post-TF 컬럼(``*_cost_tf`` /
``*_cost_usd_tf``)을 invoice 비용으로 합산.

[출력]
  - VW Invoice            : project+invoice_date 단위 1행 (project당 1개)
  - VW Invoice Claim Link : claim 1건 = 1행 (claim_pk FK, ~22,944)
"""

import polars as pl
from transforms.api import Input, LightweightInput, LightweightOutput, Output, transform

from ...schemas.invoice import Invoice, InvoiceClaimLink, InvoiceProjectLink


@transform.using(
    # VW Invoice
    output_dataset=Output(
        "ri.foundry.main.dataset.3bb78af6-eca1-41c8-b6f4-eac9b3dff0f7",
        checks=Invoice.checks(),
    ),
    # VW Invoice Claim Link
    output_link=Output(
        "ri.foundry.main.dataset.0aa52539-4363-435b-b4bd-3caa8a04cc86",
        checks=InvoiceClaimLink.checks(),
    ),
    output_invoice_project_link=Output(
        "ri.foundry.main.dataset.3559c7f8-9a2e-4015-b05e-2d7fa4c8d2b7",
        checks=InvoiceProjectLink.checks(),
    ),
    vw_warranty_claim=Input("ri.foundry.main.dataset.2627055c-0676-423d-bfa3-c519573dfbea"),
)
def compute(
    output_dataset: LightweightOutput,
    output_link: LightweightOutput,
    output_invoice_project_link: LightweightOutput,
    vw_warranty_claim: LightweightInput,
) -> None:
    claims_df = vw_warranty_claim.polars()

    # invoice_pk = VW-{project}-{invoice_date}-{invoice_id} when invoice_id is present,
    # otherwise VW-{project}-{invoice_date}-1
    # (invoice_date 는 VW Warranty Claim 상단에서 2026-02-23 으로 하드코딩되어 전파됨)
    claims_with_pk = claims_df.filter(
        pl.col("invoice_date").is_not_null() & pl.col("project").is_not_null()
    ).with_columns(
        # invoice_pk = "{customer_id}-{invoice_date}-{invoice_id|1}-{category}"
        # Field General 과 동일하게 project 를 키에서 제외해 같은 브랜드·같은 청구 배치의
        # 여러 project(MEB / non_lges / unmatched)를 하나의 invoice 로 묶는다.
        # project 는 아래 집계에서 정렬된 리스트로 보존된다.
        # customer_id=VW_{brand}, 끝에 category suffix(FA/FG 충돌 방지, Option X).
        (
            pl.col("customer_id")
            + pl.lit("-")
            + pl.col("invoice_date").cast(pl.Utf8)
            + pl.lit("-")
            + pl.when(pl.col("invoice_id").is_not_null())
            .then(pl.col("invoice_id").cast(pl.Utf8))
            .otherwise(pl.lit("1"))
            + pl.lit("-")
            + pl.col("claim_category")
        ).alias("invoice_pk"),
    )

    # ─── Invoice ↔ Claim Link (claim 1건 = 1행) ──────────────────────────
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
            (pl.col("customer_id") + pl.lit("-") + pl.col("project").fill_null("")).alias("project_pk"),
        )
        .filter(pl.col("invoice_pk").is_not_null() & pl.col("project_pk").is_not_null())
        .unique()
    )
    output_invoice_project_link.write_table(inv_proj_link)

    # ─── Invoice (project + invoice_date + invoice_id 단위 집계, 1 invoice = N repair event/claim) ───
    invoices = claims_with_pk.group_by("invoice_pk").agg(
        pl.col("customer_id").first().alias("customer_id"),
        pl.col("project").drop_nulls().unique().sort().alias("project"),
        pl.concat_str([pl.col("customer_id"), pl.col("project")], separator="-")
        .drop_nulls().unique().sort().alias("project_pk"),
        pl.col("invoice_date").first().alias("invoice_date"),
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
        (
            pl.lit("VW Invoice ")
            + pl.col("project").list.join(", ")
            + pl.lit(" ")
            + pl.col("invoice_date").cast(pl.Utf8)
        ).alias(Invoice.title),
    )

    output_dataset.write_table(
        result.select(Invoice.SCHEMA.names()).cast(Invoice.SCHEMA)
    )
