"""PSA Claim Labor Item — from psa_expenses_unified.

PSA는 claim당 labor 항목 1건 (세부 labor code 없음).
- claim_labor_item_pk: {claim_pk}-L
- labor_code: "LABOR" (generic)
- labor_hours: corrected_labor_time 컬럼 (PSA 보정값)
- TF: applicable_tf 컬럼 (campaign=1.0, RMA=가변)
- 환율: exchange rate table (EUR_USD, accounting_date 기준 asof join)
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.claim_labor_item import ClaimLaborItem


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/PSA/Harmonized/PSA Claim Labor Item",
        checks=ClaimLaborItem.checks(),
    ),
    psa_unified=Input("ri.foundry.main.dataset.c4e3fbd0-859f-42aa-85d0-a70dc23e776a"),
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
        pl.col("corrected_labor_cost").cast(pl.Float64, strict=False).fill_null(0.0).alias("_labor_cost"),
        pl.col("corrected_labor_time").cast(pl.Float64, strict=False).alias("_labor_hours"),
        pl.col("applicable_tf").cast(pl.Float64, strict=False).fill_null(1.0).alias("_tf"),
        pl.col("accounting_date").str.to_date("%Y-%m-%d", strict=False).alias("_paid_date"),
    )

    # ── labor_cost > 0 필터 ──────────────────────────────────────────────────
    df = df.filter(pl.col("_labor_cost") > 0)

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
        .alias(ClaimLaborItem.claim_pk),
    )
    df = df.with_columns(
        (pl.col(ClaimLaborItem.claim_pk) + pl.lit("-L")).alias(ClaimLaborItem.claim_labor_item_pk),
    )

    # ── 비용 계산 ────────────────────────────────────────────────────────────
    df = df.with_columns(
        (pl.col("_labor_cost") * pl.col("_fx_rate")).alias(ClaimLaborItem.labor_cost_usd),
        (pl.col("_labor_cost") * pl.col("_tf")).alias(ClaimLaborItem.labor_cost_tf),
        (pl.col("_labor_cost") * pl.col("_tf") * pl.col("_fx_rate")).alias(ClaimLaborItem.labor_cost_usd_tf),
        # cost_per_hour: labor_cost / labor_hours (null if hours is 0 or null)
        pl.when(pl.col("_labor_hours").is_not_null() & (pl.col("_labor_hours") > 0))
        .then(pl.col("_labor_cost") / pl.col("_labor_hours"))
        .otherwise(None)
        .alias("_cost_per_hour"),
    )

    # ── 최종 select ──────────────────────────────────────────────────────────
    result = df.select(
        pl.col(ClaimLaborItem.claim_labor_item_pk),
        pl.col(ClaimLaborItem.claim_pk),
        pl.col("vin").alias(ClaimLaborItem.vin),
        pl.lit(Customer.PSA).alias(ClaimLaborItem.customer_id),
        pl.lit("LABOR").alias(ClaimLaborItem.labor_code),
        pl.lit(None).cast(pl.Utf8).alias(ClaimLaborItem.labor_description),
        pl.col("_labor_hours").alias(ClaimLaborItem.labor_hours),
        pl.col("_labor_cost").alias(ClaimLaborItem.labor_cost),
        pl.col("_cost_per_hour").alias(ClaimLaborItem.cost_per_hour),
        pl.lit("EUR").alias(ClaimLaborItem.currency_code),
        pl.col("_fx_rate").alias(ClaimLaborItem.exchange_rate_to_usd),
        pl.col(ClaimLaborItem.labor_cost_usd),
        pl.col("_paid_date").alias(ClaimLaborItem.paid_date),
        pl.col("_tf").alias(ClaimLaborItem.technical_factor),
        pl.col(ClaimLaborItem.labor_cost_tf),
        pl.col(ClaimLaborItem.labor_cost_usd_tf),
        pl.col("project").alias(ClaimLaborItem.project),
        pl.lit("Pack").alias(ClaimLaborItem.component),
    )

    output_dataset.write_table(result)
