"""PSA Claim Extra Item — from psa_expenses_unified.

PSA extra cost는 3종류: courtesy, handling, other.
1 claim → 최대 3 rows (UNPIVOT).
- claim_extra_item_pk: {claim_pk}-E-{extra_code}
- extra_code: "COURTESY" / "HANDLING" / "OTHER"
- 0원인 항목은 제외
- TF: applicable_tf 컬럼 (campaign=1.0, RMA=가변)
- 환율: exchange rate table (EUR_USD, accounting_date 기준 asof join)
"""

import polars as pl
from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform

from ...schemas.customer import Customer
from ...schemas.claim_extra_item import ClaimExtraItem


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/PSA/Harmonized/PSA Claim Extra Item",
        checks=ClaimExtraItem.checks(),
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
        pl.coalesce(pl.col("corrected_courtesy_cost"), pl.col("courtesy_cost")).cast(pl.Float64, strict=False).fill_null(0.0).alias("_courtesy"),
        pl.coalesce(pl.col("corrected_handling_cost"), pl.col("handling_cost")).cast(pl.Float64, strict=False).fill_null(0.0).alias("_handling"),
        pl.coalesce(pl.col("corrected_other_cost"), pl.col("other_cost")).cast(pl.Float64, strict=False).fill_null(0.0).alias("_other"),
        pl.col("applicable_tf").cast(pl.Float64, strict=False).fill_null(1.0).alias("_tf"),
        pl.col("accounting_date").str.to_date("%Y-%m-%d", strict=False).alias("_paid_date"),
    )

    # ── claim_pk 생성 ────────────────────────────────────────────────────────
    df = df.with_columns(
        (pl.lit(Customer.PSA + "-") + pl.col("vin") + pl.lit("-") + pl.col("claim_id") + pl.lit("-") + pl.col("claim_type"))
        .alias("_claim_pk"),
    )

    # ── UNPIVOT: 1 row → 최대 3 rows ────────────────────────────────────────
    # courtesy
    courtesy = (
        df.filter(pl.col("_courtesy") > 0)
        .select("_claim_pk", "vin", "_courtesy", "_tf", "_paid_date", "project")
        .with_columns(
            pl.lit("COURTESY").alias("_extra_code"),
            pl.col("_courtesy").alias("_extra_cost"),
        )
    )
    # handling
    handling = (
        df.filter(pl.col("_handling") > 0)
        .select("_claim_pk", "vin", "_handling", "_tf", "_paid_date", "project")
        .with_columns(
            pl.lit("HANDLING").alias("_extra_code"),
            pl.col("_handling").alias("_extra_cost"),
        )
    )
    # other
    other = (
        df.filter(pl.col("_other") > 0)
        .select("_claim_pk", "vin", "_other", "_tf", "_paid_date", "project")
        .with_columns(
            pl.lit("OTHER").alias("_extra_code"),
            pl.col("_other").alias("_extra_cost"),
        )
    )

    # concat 3 types
    extras = pl.concat(
        [
            courtesy.select("_claim_pk", "vin", "_extra_code", "_extra_cost", "_tf", "_paid_date", "project"),
            handling.select("_claim_pk", "vin", "_extra_code", "_extra_cost", "_tf", "_paid_date", "project"),
            other.select("_claim_pk", "vin", "_extra_code", "_extra_cost", "_tf", "_paid_date", "project"),
        ],
        how="vertical",
    )

    # ── 환율 join ────────────────────────────────────────────────────────────
    extras = extras.sort("_paid_date")
    extras = extras.join_asof(
        fx,
        left_on="_paid_date",
        right_on="_fx_date",
        strategy="backward",
    )

    # ── PK + 비용 계산 ───────────────────────────────────────────────────────
    extras = extras.with_columns(
        (pl.col("_claim_pk") + pl.lit("-E-") + pl.col("_extra_code"))
        .alias(ClaimExtraItem.claim_extra_item_pk),
        (pl.col("_extra_cost") * pl.col("_fx_rate")).alias(ClaimExtraItem.extra_cost_usd),
        (pl.col("_extra_cost") * pl.col("_tf")).alias(ClaimExtraItem.extra_cost_tf),
        (pl.col("_extra_cost") * pl.col("_tf") * pl.col("_fx_rate")).alias(ClaimExtraItem.extra_cost_usd_tf),
    )

    # ── 최종 select ──────────────────────────────────────────────────────────
    result = extras.select(
        pl.col(ClaimExtraItem.claim_extra_item_pk),
        pl.col("_claim_pk").alias(ClaimExtraItem.claim_pk),
        pl.col("vin").alias(ClaimExtraItem.vin),
        pl.lit(Customer.PSA).alias(ClaimExtraItem.customer_id),
        pl.col("_extra_code").alias(ClaimExtraItem.extra_code),
        pl.lit(None).cast(pl.Utf8).alias(ClaimExtraItem.extra_description),
        pl.col("_extra_cost").alias(ClaimExtraItem.extra_cost),
        pl.lit("EUR").alias(ClaimExtraItem.currency_code),
        pl.col("_fx_rate").alias(ClaimExtraItem.exchange_rate_to_usd),
        pl.col(ClaimExtraItem.extra_cost_usd),
        pl.col("_paid_date").alias(ClaimExtraItem.paid_date),
        pl.col("_tf").alias(ClaimExtraItem.technical_factor),
        pl.col(ClaimExtraItem.extra_cost_tf),
        pl.col(ClaimExtraItem.extra_cost_usd_tf),
        pl.col("project").alias(ClaimExtraItem.project),
        pl.lit("Pack").alias(ClaimExtraItem.component),
    )

    output_dataset.write_table(result)
