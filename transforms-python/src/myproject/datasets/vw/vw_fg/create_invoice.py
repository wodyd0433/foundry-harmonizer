"""VW FG Invoice — VW Claims Initial → Invoice + InvoiceClaimLink + InvoiceProjectLink.

기존 VW FA 패턴 (vw/create_invoice_table.py) 참조: 하나의 transform 에서 3개 출력.
- Invoice: invoice_pk 별 비용 집계 (모든 프로젝트 통합, Common_Freightcost 포함)
- InvoiceClaimLink: (invoice_pk, claim_pk, repair_event_pk) 매핑
- InvoiceProjectLink: (invoice_pk, project_pk) unique 쌍

invoice_pk = "{customer_id}-{note_number}-{invoice_date}-General"
  → AUDI FG 와 동일하게 project 를 PK 에서 제외. note_number 가 인보이스 식별자 역할.

Common_Freightcost: freight_cost_invoice > 0 인 인보이스에 합성 freight 행 추가.
freight 비용은 extra_cost/total_cost 에 합산, "Common_Freightcost" 프로젝트 배열에 포함.

엔진: Lightweight (Polars). Rule D-1. ~348 + ~30 freight 행.
"""
import polars as pl
from transforms.api import transform, Input, Output

from myproject.datasets.vw.vw_fg import _constants as C
from myproject.schemas.invoice import Invoice, InvoiceClaimLink, InvoiceProjectLink

# 집계용 공통 컬럼(이름은 기존 유지) ← 청구 줄의 TF 적용 후 금액 컬럼.
# freight 합성 행은 TF 대상이 아니므로 freight_cost_invoice 를 그대로 쓴다.
TF_COST_COLUMNS = {
    "material_cost_before_tf": "material_cost_tf",
    "labour_cost_before_tf": "labour_cost_tf",
    "additional_cost_before_tf": "additional_cost_tf",
    "total_cost_before_tf": "total_cost_tf",
    "material_cost_before_tf_usd": "material_cost_tf_usd",
    "labour_cost_before_tf_usd": "labour_cost_tf_usd",
    "additional_cost_before_tf_usd": "additional_cost_tf_usd",
    "total_cost_before_tf_usd": "charged_amount_tf_usd",
}


@transform.using(
    source=Input("ri.foundry.main.dataset.fb1b45e7-34ef-46ea-929b-1cae7f35d63d"),
    invoice_out=Output("ri.foundry.main.dataset.294d8a3e-1e9d-4796-ae9c-f5af1e6e145c", checks=Invoice.checks("VW FG")),
    invoice_claim_link_out=Output(
        "ri.foundry.main.dataset.307e8533-ffd0-4406-b380-e78b948d188b",
        checks=InvoiceClaimLink.checks("VW FG"),
    ),
    invoice_project_link_out=Output(
        "ri.foundry.main.dataset.d0a6d3ed-407d-4b24-a572-27bb2eca0e2f",
        checks=InvoiceProjectLink.checks("VW FG"),
    ),
)
def compute(source, invoice_out, invoice_claim_link_out, invoice_project_link_out):
    df = source.polars(lazy=True)

    # 중복 제거 + null 필터 + Credit 인보이스 제외
    base_df = df.unique().filter(
        pl.col("vin").is_not_null()
        & (pl.col("vin") != "")
        & pl.col("repair_date").is_not_null()
        & (pl.col("invoice_type") == C.DEBIT_INVOICE_TYPE)
    )

    # customer_id 사전 계산 (PK 함수가 pl.col("customer_id") 를 참조)
    base_df = base_df.with_columns(C.customer_id_expr().alias("customer_id"))

    # PK 생성 (base claims)
    base_df = base_df.with_columns(
        C.claim_pk_expr().alias("claim_pk"),
        C.repair_event_pk_expr().alias("repair_event_pk"),
        C.invoice_pk_expr().alias("invoice_pk"),
        C.project_pk_expr().alias("project_pk"),
    )
    # 인보이스 금액은 VW 문서 지급액 기준(TF 적용 후). 청구 줄·정산과 같은 기준.
    base_df = base_df.with_columns(
        pl.col(source_col).alias(target_col) for target_col, source_col in TF_COST_COLUMNS.items()
    )

    # ── Freight 합성 행: freight_cost_invoice > 0 인 인보이스별 1행 ──────────
    freight_source = df.unique().filter(
        (pl.col("invoice_type") == C.DEBIT_INVOICE_TYPE)
        & pl.col("freight_cost_invoice").is_not_null()
        & (pl.col("freight_cost_invoice") > 0)
        & pl.col("invoice_date").is_not_null()
    ).with_columns(
        C.customer_id_expr().alias("customer_id"),
    )

    freight_agg = freight_source.group_by(
        "customer_id", "note_number", "invoice_date"
    ).agg(
        pl.col("freight_cost_invoice").first().alias("_freight_cost"),
        pl.col("currency").first().alias("_currency"),
        pl.col("exchange_rate").first().alias("_exchange_rate"),
        pl.col("invoice_id").first().alias("_invoice_id"),
    )

    # freight 합성 행에 invoice_pk 포함 (base 와 동일한 PK 공식)
    freight_rows = freight_agg.with_columns(
        C.invoice_pk_expr().alias("invoice_pk"),
        C.freight_claim_pk_expr().alias("claim_pk"),
        C.freight_repair_event_pk_expr().alias("repair_event_pk"),
        pl.lit(C.FREIGHT_PROJECT).alias("project"),
        (pl.col("customer_id") + pl.lit("-") + pl.lit(C.FREIGHT_PROJECT)).alias("project_pk"),
    ).select(
        pl.col("invoice_pk"),
        pl.col("claim_pk"),
        pl.col("repair_event_pk"),
        pl.col("project"),
        pl.col("project_pk"),
        pl.col("_invoice_id").alias("invoice_id"),
        pl.col("customer_id"),
        pl.col("invoice_date"),
        # freight 비용 매핑 (Invoice 집계에 합산됨)
        pl.lit(0.0).alias("material_cost_before_tf"),
        pl.lit(0.0).alias("labour_cost_before_tf"),
        pl.col("_freight_cost").alias("additional_cost_before_tf"),
        pl.col("_freight_cost").alias("total_cost_before_tf"),
        pl.lit(0.0).alias("material_cost_before_tf_usd"),
        pl.lit(0.0).alias("labour_cost_before_tf_usd"),
        (pl.col("_freight_cost") * pl.col("_exchange_rate")).alias("additional_cost_before_tf_usd"),
        (pl.col("_freight_cost") * pl.col("_exchange_rate")).alias("total_cost_before_tf_usd"),
        pl.col("_currency").alias("currency"),
        pl.col("_exchange_rate").alias("exchange_rate"),
    )

    # base + freight 병합: 공통 컬럼만 선택
    _common_cols = [
        "invoice_pk", "claim_pk", "repair_event_pk", "project", "project_pk",
        "invoice_id", "customer_id", "invoice_date",
        "material_cost_before_tf", "labour_cost_before_tf",
        "additional_cost_before_tf", "total_cost_before_tf",
        "material_cost_before_tf_usd", "labour_cost_before_tf_usd",
        "additional_cost_before_tf_usd", "total_cost_before_tf_usd",
        "currency", "exchange_rate",
    ]
    combined = pl.concat(
        [base_df.select(_common_cols), freight_rows.select(_common_cols)],
        how="vertical_relaxed",
    )

    # ── Invoice: invoice_pk 별 집계 ──────────────────────────────────────────
    invoice = combined.group_by(Invoice.invoice_pk).agg(
        pl.col("invoice_id").first().alias(Invoice.invoice_id),
        pl.col("customer_id").first().alias(Invoice.customer_id),
        pl.col("project").drop_nulls().unique().sort().alias(Invoice.project),
        pl.col("project_pk").drop_nulls().unique().sort().alias(Invoice.project_pk),
        pl.col("invoice_date").first().alias(Invoice.invoice_date),
        pl.len().cast(pl.Int64).alias(Invoice.claim_count),
        # 비용 합산 (freight 포함)
        pl.col("material_cost_before_tf").sum().alias(Invoice.part_cost),
        pl.col("labour_cost_before_tf").sum().alias(Invoice.labor_cost),
        pl.col("additional_cost_before_tf").sum().alias(Invoice.extra_cost),
        pl.col("total_cost_before_tf").sum().alias(Invoice.total_cost),
        # USD (freight 포함). 환율 없는 행이 있으면 0 이 아니라 null.
        C.usd_sum_expr("material_cost_before_tf_usd").alias(Invoice.part_cost_usd),
        C.usd_sum_expr("labour_cost_before_tf_usd").alias(Invoice.labor_cost_usd),
        C.usd_sum_expr("additional_cost_before_tf_usd").alias(Invoice.extra_cost_usd),
        C.usd_sum_expr("total_cost_before_tf_usd").alias(Invoice.total_cost_usd),
        pl.concat_list(pl.lit(C.CLAIM_CATEGORY)).alias(Invoice.claim_categories),
        # 통화/환율
        pl.col("currency").first().alias(Invoice.currency_code),
        pl.col("exchange_rate").first().alias(Invoice.exchange_rate_to_usd),
        # 기타
        pl.lit(None, dtype=pl.Utf8).first().alias(Invoice.title),
    )

    invoice_out.write_table(
        invoice.select(Invoice.SCHEMA.names()).cast(Invoice.SCHEMA)
    )

    # ── InvoiceClaimLink: (invoice_pk, claim_pk, repair_event_pk) ────────────
    invoice_claim_link = combined.select(
        pl.col(InvoiceClaimLink.invoice_pk),
        pl.col(InvoiceClaimLink.claim_pk),
        pl.col(InvoiceClaimLink.repair_event_pk),
    ).unique()

    invoice_claim_link_out.write_table(invoice_claim_link)

    # ── InvoiceProjectLink: (invoice_pk, project_pk) unique ──────────────────
    invoice_project_link = combined.select(
        pl.col(InvoiceProjectLink.invoice_pk),
        pl.col(InvoiceProjectLink.project_pk),
    ).unique()

    invoice_project_link_out.write_table(invoice_project_link)
