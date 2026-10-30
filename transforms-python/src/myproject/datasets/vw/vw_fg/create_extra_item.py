"""VW FG Claim Extra Item — VW Claims Initial → 표준 ClaimExtraItem 스키마.

1. Base extra items: additional_cost > 0 인 행 (기존 로직 유지)
2. Freight extra items: freight_cost_invoice > 0 인 인보이스별 1행 (AUDI FG 방식)

엔진: Lightweight (Polars). Rule D-1.
"""
import polars as pl
from transforms.api import transform, Input, Output

from myproject.datasets.vw.vw_fg import _constants as C
from myproject.schemas.claim_extra_item import ClaimExtraItem


@transform.using(
    source=Input("ri.foundry.main.dataset.fb1b45e7-34ef-46ea-929b-1cae7f35d63d"),
    output=Output("ri.foundry.main.dataset.3abf4e37-ae53-4f1e-b1c9-31bc60604586", checks=ClaimExtraItem.checks("VW FG")),
)
def compute(source, output):
    df = source.polars(lazy=True)

    # ── Base Extra Items: additional_cost > 0 인 행 ──────────────────────────
    base_df = df.unique().filter(
        pl.col("vin").is_not_null()
        & (pl.col("vin") != "")
        & pl.col("repair_date").is_not_null()
        & (pl.col("invoice_type") == C.DEBIT_INVOICE_TYPE)
        & pl.col("additional_cost_before_tf").is_not_null()
        & (pl.col("additional_cost_before_tf").abs() > 0)
    )

    base_df = base_df.with_columns(C.customer_id_expr().alias("customer_id"))

    base_items = base_df.select(
        C.line_item_pk_expr("EXTRA").alias(ClaimExtraItem.claim_extra_item_pk),
        C.claim_pk_expr().alias(ClaimExtraItem.claim_pk),
        pl.col("vin").alias(ClaimExtraItem.vin),
        pl.col("customer_id").alias(ClaimExtraItem.customer_id),
        pl.lit(C.EXTRA_CODE).alias(ClaimExtraItem.extra_code),
        pl.lit("Additional Cost").alias(ClaimExtraItem.extra_description),
        pl.col("additional_cost_before_tf").alias(ClaimExtraItem.extra_cost),
        pl.col("currency").alias(ClaimExtraItem.currency_code),
        pl.col("exchange_rate").alias(ClaimExtraItem.exchange_rate_to_usd),
        pl.col("additional_cost_before_tf_usd").alias(ClaimExtraItem.extra_cost_usd),
        pl.col("technical_factor").alias(ClaimExtraItem.technical_factor),
        pl.col("additional_cost_tf").alias(ClaimExtraItem.extra_cost_tf),
        pl.col("additional_cost_tf_usd").alias(ClaimExtraItem.extra_cost_usd_tf),
        pl.col("invoice_date").alias(ClaimExtraItem.paid_date),
        pl.col("project").alias(ClaimExtraItem.project),
        pl.lit(C.COMPONENT).alias(ClaimExtraItem.component),
        pl.col("invoice_id").alias(ClaimExtraItem.source_invoice_id),
        pl.col("source_file_name").alias(ClaimExtraItem.source_file_name),
    )

    # ── Freight Extra Items: freight_cost_invoice > 0 인 인보이스별 1행 ──────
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
        pl.col("source_file_name").first().alias("_source_file_name"),
    )

    freight_items = freight_agg.select(
        # PK: freight_claim_pk + "-EXTRA"
        (C.freight_claim_pk_expr() + pl.lit("-EXTRA")).alias(
            ClaimExtraItem.claim_extra_item_pk
        ),
        C.freight_claim_pk_expr().alias(ClaimExtraItem.claim_pk),
        # vin = null (freight 는 특정 차량과 무관)
        pl.lit(None, dtype=pl.Utf8).alias(ClaimExtraItem.vin),
        pl.col("customer_id").alias(ClaimExtraItem.customer_id),
        pl.lit("FREIGHT").alias(ClaimExtraItem.extra_code),
        pl.lit("Common Freight Cost").alias(ClaimExtraItem.extra_description),
        pl.col("_freight_cost").alias(ClaimExtraItem.extra_cost),
        pl.col("_currency").alias(ClaimExtraItem.currency_code),
        pl.col("_exchange_rate").alias(ClaimExtraItem.exchange_rate_to_usd),
        (pl.col("_freight_cost") * pl.col("_exchange_rate")).alias(
            ClaimExtraItem.extra_cost_usd
        ),
        # TF = 1.0 (freight 에 TF 미적용)
        pl.lit(1.0).alias(ClaimExtraItem.technical_factor),
        pl.col("_freight_cost").alias(ClaimExtraItem.extra_cost_tf),
        (pl.col("_freight_cost") * pl.col("_exchange_rate")).alias(
            ClaimExtraItem.extra_cost_usd_tf
        ),
        pl.col("invoice_date").alias(ClaimExtraItem.paid_date),
        pl.lit(C.FREIGHT_PROJECT).alias(ClaimExtraItem.project),
        pl.lit("Freight").alias(ClaimExtraItem.component),
        pl.col("_invoice_id").alias(ClaimExtraItem.source_invoice_id),
        pl.col("_source_file_name").alias(ClaimExtraItem.source_file_name),
    )

    # ── 병합: base + freight ─────────────────────────────────────────────────
    result = pl.concat([base_items, freight_items], how="vertical_relaxed")

    output.write_table(result)
