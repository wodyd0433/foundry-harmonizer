"""HKMC Claim Labor Item harmonization.

Extracts labor-level line items from HKMC intermediate claims
to produce the common ClaimLaborItem schema.

HQ and WA are processed separately then unioned:
  - HQ: all rows (title_index="H"), each row = one claim with labor info
  - WA: only "D" rows (detail line items with actual labor_code)
"""
from transforms.api import transform, Input, Output, LightweightInput, LightweightOutput
import polars as pl

from ...schemas.customer import Customer
from ...schemas.claim_labor_item import ClaimLaborItem
from ..fca.utils import generate_claim_pk


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.0bee6a53-46f8-4bfd-93f0-68c58f0cfdeb",
        checks=ClaimLaborItem.checks(),
    ),
    hkmc_intermediate=Input("ri.foundry.main.dataset.6ff0db87-4e20-445c-86f8-0673c5e9e04a"),
    exchange_rate=Input("ri.foundry.main.dataset.c62eac99-b031-47ec-b709-abd6fa27b66f"),
    tb_labor_code_wa=Input("ri.foundry.main.dataset.dae8d710-b4bd-4417-9dde-97394168080c"),
)
def compute(
    output_dataset: LightweightOutput,
    hkmc_intermediate: LightweightInput,
    exchange_rate: LightweightInput,
    tb_labor_code_wa: LightweightInput,
):
    df = hkmc_intermediate.polars()
    fx = exchange_rate.polars()

    # ===== Prepare exchange rate (multi-currency: KRW + EUR) =====
    fx = (
        fx.select(
            pl.col("date").alias("_fx_date"),
            (pl.col("KRW_USD_1000") / 1000.0).alias("_fx_krw_usd"),
            pl.col("EUR_USD").alias("_fx_eur_usd"),
        )
        .sort("_fx_date")
        .drop_nulls(subset=["_fx_date"])
    )

    # ===== Split HQ and WA =====
    hq = df.filter(pl.col("claim_id").str.starts_with("HQ_"))
    wa = df.filter(
        (pl.col("title_index") == "D") & pl.col("claim_id").str.starts_with("WA_")
    )

    # ===== Filter: only rows with actual labor_code =====
    hq = hq.filter(pl.col("labor_code").is_not_null() & (pl.col("labor_code") != ""))
    wa = wa.filter(pl.col("labor_code").is_not_null() & (pl.col("labor_code") != ""))

    # Deduplicate exact duplicate rows (source data quality)
    wa = wa.unique()

    # Join WA with TB_Labor_Code(WA) to get labor_description
    labor_code_map = (
        tb_labor_code_wa.polars()
        .select("labor_code", pl.col("labor_description").alias("_wa_labor_description"))
        .unique(subset=["labor_code"])
    )
    wa = wa.join(labor_code_map, on="labor_code", how="left")

    # ===== Add placeholder labor_description to HQ =====
    hq = hq.with_columns(pl.lit(None).cast(pl.Utf8).alias("_wa_labor_description"))

    # ===== Union HQ + WA =====
    labor = pl.concat([hq, wa])

    # ===== Common processing (FCA pattern) =====
    labor = labor.with_columns(
        pl.col("vin").fill_null("Null").replace("", "Null").alias("_vin_for_pk"),
        pl.lit(Customer.HKMC).alias("customer_id"),
        pl.col("labor_cost").cast(pl.Float64),
    )

    # Generate claim_pk
    labor = labor.with_columns(
        generate_claim_pk("customer_id", "_vin_for_pk", "claim_id").alias(ClaimLaborItem.claim_pk),
    )

    # Generate _group_idx using cum_count (FCA pattern)
    labor = labor.with_columns(
        pl.cum_count("labor_code").over("_vin_for_pk", "claim_id", "labor_code").alias("_group_idx"),
    )

    # Generate claim_labor_item_pk (FCA pattern: claim_pk + labor_code + group_idx)
    labor = labor.with_columns(
        (
            pl.col(ClaimLaborItem.claim_pk)
            + pl.lit("-L-")
            + pl.col("labor_code")
            + pl.lit("-")
            + pl.col("_group_idx").cast(pl.Utf8)
        ).alias(ClaimLaborItem.claim_labor_item_pk),
    )

    # Technical factor
    labor = labor.with_columns(
        (pl.col("technical_factor") / 100.0).alias("_tf"),
    )

    # Join exchange rate (asof on invoice_date)
    labor = labor.sort("invoice_date")
    labor = labor.join_asof(
        fx,
        left_on="invoice_date",
        right_on="_fx_date",
        strategy="backward",
    )

    # Select FX rate based on currency_code
    labor = labor.with_columns(
        pl.when(pl.col("currency_code") == "EUR")
        .then(pl.col("_fx_eur_usd"))
        .otherwise(pl.col("_fx_krw_usd"))
        .alias("_fx_rate"),
    )

    # Compute costs
    labor = labor.with_columns(
        (pl.col("labor_cost") * pl.col("_fx_rate")).alias(ClaimLaborItem.labor_cost_usd),
        (pl.col("labor_cost") * pl.col("_tf")).alias(ClaimLaborItem.labor_cost_tf),
        (pl.col("labor_cost") * pl.col("_tf") * pl.col("_fx_rate")).alias(ClaimLaborItem.labor_cost_usd_tf),
    )

    # Final select
    result = labor.select(
        pl.col(ClaimLaborItem.claim_labor_item_pk),
        pl.col(ClaimLaborItem.claim_pk),
        pl.col("vin").alias(ClaimLaborItem.vin),
        pl.col("customer_id").alias(ClaimLaborItem.customer_id),
        pl.col("labor_code").alias(ClaimLaborItem.labor_code),
        pl.col("_wa_labor_description").alias(ClaimLaborItem.labor_description),
        pl.col("labor_time").cast(pl.Float64).alias(ClaimLaborItem.labor_hours),
        pl.col("labor_cost").alias(ClaimLaborItem.labor_cost),
        pl.col("labor_rate").cast(pl.Float64).alias(ClaimLaborItem.cost_per_hour),
        pl.col("currency_code").alias(ClaimLaborItem.currency_code),
        pl.col("_fx_rate").alias(ClaimLaborItem.exchange_rate_to_usd),
        pl.col(ClaimLaborItem.labor_cost_usd),
        pl.lit(None).cast(pl.Date).alias(ClaimLaborItem.paid_date),
        pl.col("_tf").alias(ClaimLaborItem.technical_factor),
        pl.col(ClaimLaborItem.labor_cost_tf),
        pl.col(ClaimLaborItem.labor_cost_usd_tf),
        pl.col("project").alias(ClaimLaborItem.project),
        pl.lit("Pack").alias(ClaimLaborItem.component),
    )

    output_dataset.write_table(result)
