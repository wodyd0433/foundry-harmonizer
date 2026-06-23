"""PSA Claim Part Item — from psa_expenses_unified.

PSA는 claim당 part 항목 1건 (세부 part number 없음).
- claim_part_item_pk: {claim_pk}-P
- part_number: null (PSA에 부품번호 없음)
- TF: applicable_tf 컬럼 (campaign=1.0, RMA=가변)
- 환율: exchange rate table (EUR_USD, accounting_date 기준 asof join)
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.claim_part_item import ClaimPartItem


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/PSA/Harmonized/PSA Claim Part Item",
        checks=ClaimPartItem.checks(),
    ),
    psa_unified=Input("ri.foundry.main.dataset.c067f526-567a-4ef9-b8fd-b7cc9197213f"),
    exchange_rate=Input("ri.foundry.main.dataset.c62eac99-b031-47ec-b709-abd6fa27b66f"),
)
def compute(output_dataset: LightweightOutput, psa_unified: LightweightInput, exchange_rate: LightweightInput) -> None:
    df = psa_unified.polars()

    # ── 환율 테이블 준비 ─────────────────────────────────────────────────────
    fx = (
        exchange_rate.polars()
        .select(
            pl.col("date").alias("_fx_date"),
            pl.col("EUR_USD").alias("_fx_rate"),
        )
        .sort("_fx_date")
        .drop_nulls(subset=["_fx_date", "_fx_rate"])
    )



    # ── 타입 변환 ────────────────────────────────────────────────────────────
    df = df.with_columns(
        pl.col("part_cost").cast(pl.Float64, strict=False).fill_null(0.0).alias("_part_cost"),
        pl.col("applicable_tf").cast(pl.Float64, strict=False).fill_null(1.0).alias("_tf"),
        pl.col("accounting_date").str.to_date("%Y-%m-%d", strict=False).alias("_paid_date"),
    )

    # ── part_cost > 0 필터 ───────────────────────────────────────────────────
    df = df.filter(pl.col("_part_cost") > 0)

    # ── 환율 join (accounting_date 기준) ─────────────────────────────────────
    df = df.sort("_paid_date")
    df = df.join_asof(
        fx,
        left_on="_paid_date",
        right_on="_fx_date",
        strategy="backward",
    )

    # ── PK 생성 ──────────────────────────────────────────────────────────────
    df = df.with_columns(
        (pl.lit(Customer.PSA + "-") + pl.col("vin") + pl.lit("-") + pl.col("claim_id") + pl.lit("-") + pl.col("claim_type"))
        .alias(ClaimPartItem.claim_pk),
    )
    df = df.with_columns(
        (pl.col(ClaimPartItem.claim_pk) + pl.lit("-P")).alias(ClaimPartItem.claim_part_item_pk),
    )

    # ── 비용 계산 ────────────────────────────────────────────────────────────
    df = df.with_columns(
        (pl.col("_part_cost") * pl.col("_fx_rate")).alias(ClaimPartItem.part_cost_usd),
        (pl.col("_part_cost") * pl.col("_tf")).alias(ClaimPartItem.part_cost_tf),
        (pl.col("_part_cost") * pl.col("_tf") * pl.col("_fx_rate")).alias(ClaimPartItem.part_cost_usd_tf),
    )

    # ── 최종 select ──────────────────────────────────────────────────────────
    result = df.select(
        pl.col(ClaimPartItem.claim_part_item_pk),
        pl.col(ClaimPartItem.claim_pk),
        pl.col("vin").alias(ClaimPartItem.vin),
        pl.lit(Customer.PSA).alias(ClaimPartItem.customer_id),
        pl.when(pl.col("recall_type") == "corrosion")
            .then(pl.lit("CORROSION"))
            .otherwise(pl.lit(None).cast(pl.Utf8))
            .alias(ClaimPartItem.part_number),
        pl.lit(None).cast(pl.Utf8).alias(ClaimPartItem.part_description),
        pl.lit(None).cast(pl.Int64).alias(ClaimPartItem.quantity),
        pl.col("_part_cost").alias(ClaimPartItem.part_cost),
        pl.lit("EUR").alias(ClaimPartItem.currency_code),
        pl.col("_fx_rate").alias(ClaimPartItem.exchange_rate_to_usd),
        pl.col(ClaimPartItem.part_cost_usd),
        pl.col("_paid_date").alias(ClaimPartItem.paid_date),
        pl.col("_tf").alias(ClaimPartItem.technical_factor),
        pl.col(ClaimPartItem.part_cost_tf),
        pl.col(ClaimPartItem.part_cost_usd_tf),
        pl.col("project").alias(ClaimPartItem.project),
        pl.lit("Pack").alias(ClaimPartItem.component),
    )

    output_dataset.write_table(result)
